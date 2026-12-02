"""E1 scoring helpers. Statistics are the pinned production functions (score, interval) loaded through
workstream D's probe_kernels.py; this file only assembles out-of-fold predictions and per-donor values.
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import e1_common as c

COLS = ("macro_all", "acc_all", "macro_closed", "acc_closed")


class Context:
    def __init__(self, cohort, a):
        self.cohort, self.a, self.cfg = cohort, a, c.COHORTS[cohort]
        self.k = c.kernels()
        self.y = a[self.cfg["label"]].astype(str).to_numpy()
        self.universe = sorted(set(self.y))
        code_of = {label: i for i, label in enumerate(self.universe)}
        self.ycode = np.array([code_of[v] for v in self.y], dtype=np.int64)
        self.code_universe = list(range(len(self.universe)))
        self.donors = sorted(a.donor_id.astype(str).unique())
        donor = a.donor_id.astype(str).to_numpy()
        self.rows = [np.flatnonzero(donor == d) for d in self.donors]
        self.fold_of_donor = [int(a.donor_fold.to_numpy()[r[0]]) for r in self.rows]
        self.weights = c.load_weights(cohort, self.donors)
        self._score = self.k.core().score
        self._interval = self.k.summary().interval

    def donor_scores(self, pred_codes, eligible):
        """Per test donor: macro recall and accuracy, all-query and training-supported closed set (pinned score())."""
        out = {name: np.full(len(self.donors), np.nan) for name in COLS}
        out["supported"] = np.zeros(len(self.donors), dtype=np.int64)
        for i, rows in enumerate(self.rows):
            r, _ = self._score(self.ycode[rows], pred_codes[rows], eligible[rows], self.code_universe)
            for name, key in zip(COLS, ("all_macro_recall", "all_accuracy", "closed_macro_recall", "closed_accuracy")):
                out[name][i] = np.nan if r[key] is None else r[key]
            out["supported"][i] = r["eligible_cells"]
        return out

    def summarize(self, values):
        """Equal-donor mean with the conditional 2.5-97.5 percentile interval of the stored donor-multinomial draws."""
        v = np.asarray(values, dtype=float)
        iv = self._interval(v, self.weights, self.donors)
        return dict(estimate=float(np.nanmean(v)) if np.isfinite(v).any() else float("nan"), low=iv["low"], high=iv["high"],
                    informative_donors=iv["informative_donors"], valid_resamples=iv["valid_resamples"])

    def pooled_accuracy(self, pred_codes):
        return float((pred_codes == self.ycode).mean())


def knn_vote(neighbor_codes, k, n_classes, class_counts=None):
    """Majority vote among the k nearest training cells; ties -> smallest label (as sklearn). Optional 1/class-size weights."""
    nb = neighbor_codes[:, :k].astype(np.int64)
    votes = np.zeros((len(nb), n_classes), dtype=np.float64)
    np.add.at(votes, (np.repeat(np.arange(len(nb)), k), nb.ravel()), 1.0)
    if class_counts is not None:
        votes = votes / np.maximum(class_counts, 1)[None, :]
    return votes.argmax(1)


def load_unit(cohort, rep, fold, unit_id):
    npz, marker = c.unit_paths(cohort, rep, fold, unit_id)
    m = c.read(marker)
    c.need(c.sha(npz) == m["npz_sha256"], "Unit array changed: " + str(npz))
    b = m["binding"]
    c.need((b["cohort"], b["rep"], b["fold"], b["unit"]) == (cohort, rep, fold, unit_id), "Unit identity differs")
    return np.load(npz), m

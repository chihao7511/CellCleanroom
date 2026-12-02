#!/usr/bin/env python
"""B2 step 6 — independent numerical replay from the gzip prediction files. Does not import b2_common, the runner or the
scorer; recomputes identities, headline metrics, every pairwise contrast and interval, and compares with the scorer.
Usage: python -I 06_independent_replay.py [--root DIR] [--pred-dir DIR] [--score-dir DIR]"""
import argparse, csv, gzip, hashlib, itertools, json, os, sys
from collections import defaultdict
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="/path/to/cellcleanroom_work/work/revision/B2_lung_reference_transfer")
ap.add_argument("--pred-dir", default=None); ap.add_argument("--score-dir", default=None)
a = ap.parse_args()
ROOT = a.root; PRED = a.pred_dir or os.path.join(ROOT, "results/predictions"); SCORE = a.score_dir or os.path.join(ROOT, "results/scores")
def digest(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()
def rows(p):
    with gzip.open(p, "rt", newline="") as f: return list(csv.DictReader(f))
def table(p):
    with open(p, newline="") as f: return list(csv.DictReader(f, delimiter="\t"))
panels = json.load(open(os.path.join(ROOT, "results/panels/PANELS.json")))
REFS = ["Misharin_Budinger_2018", "Lafyatis_Rojas_2019", "Teichmann_Meyer_2019", "Meyer_2021", "Schiller_2021", "Krasnow_2020", "Meyer_2019"]
metrics = {(r["label_set"], r["composition"], r["reference"], r["metric"], r["label"]): float(r["value"]) for r in table(os.path.join(SCORE, "metrics_long.tsv"))}
pairs = {(r["label_set"], r["composition"], r["reference_A"], r["reference_B"]): r for r in table(os.path.join(SCORE, "pairwise_contrasts.tsv"))}
checked, worst, n_fits, n_pairs = 0, 0.0, 0, 0
def cmp(x, y):
    global checked, worst
    checked += 1; worst = max(worst, abs(x - y)); assert abs(x - y) < 1e-9, (x, y)
for ls, comp_info in panels["composition"].items():
    labels = comp_info["labels"]
    qpath = os.path.join(ROOT, "results/panels", comp_info["query"]["manifest"]); assert digest(qpath) == comp_info["query"]["sha256"]
    q = rows(qpath); donors = sorted({r["donor"] for r in q}); nd = len(donors); pos = {d: i for i, d in enumerate(donors)}
    draws = np.random.default_rng(2707).integers(0, nd, size=(10000, nd))
    store = {}
    for comp in ("native", "matched"):
        for ref in REFS:
            path = os.path.join(PRED, "%s_%s_%s__query.csv.gz" % (ls, comp, ref))
            if not os.path.exists(path): continue
            p = rows(path); n_fits += 1
            assert len(p) == len(q) and all(x["cell_id"] == y["cell_id"] and x["donor"] == y["donor"] and x["y_true"] == y["label"] for x, y in zip(p, q))
            ok = defaultdict(int); tot = defaultdict(int); okl = defaultdict(int); totl = defaultdict(int); predl = defaultdict(int)
            cd = np.zeros((nd, len(labels))); sd = np.zeros((nd, len(labels))); lpos = {l: i for i, l in enumerate(labels)}
            for x in p:
                hit = x["y_true"] == x["y_pred"]; ok[x["donor"]] += hit; tot[x["donor"]] += 1; okl[x["y_true"]] += hit; totl[x["y_true"]] += 1; predl[x["y_pred"]] += 1
                sd[pos[x["donor"]], lpos[x["y_true"]]] += 1; cd[pos[x["donor"]], lpos[x["y_true"]]] += hit
            acc_d = np.array([ok[d] / tot[d] for d in donors]); dea = float(acc_d.mean()); pooled = sum(ok.values()) / len(p)
            rec = [okl[l] / totl[l] for l in labels]; prec = [okl[l] / predl[l] if predl[l] else 0.0 for l in labels]
            f1 = [2 * pr * rc / (pr + rc) if pr + rc else 0.0 for pr, rc in zip(prec, rec)]
            cmp(dea, metrics[(ls, comp, ref, "donor_equal_accuracy", "")]); cmp(pooled, metrics[(ls, comp, ref, "pooled_accuracy", "")])
            cmp(float(np.mean(rec)), metrics[(ls, comp, ref, "macro_recall", "")]); cmp(float(np.mean(f1)), metrics[(ls, comp, ref, "macro_f1", "")])
            for l, r_ in zip(labels, rec): cmp(r_, metrics[(ls, comp, ref, "per_label_recall", l)])
            b_acc = acc_d[draws].mean(axis=1)                                   # explicit donor resampling, not the weight-matrix shortcut
            cs, ss = cd[draws].sum(axis=1), sd[draws].sum(axis=1)
            with np.errstate(invalid="ignore", divide="ignore"):
                b_mr = np.nanmean(np.where(ss > 0, cs / ss, np.nan), axis=1)
            store[(comp, ref)] = (dea, float(np.mean(rec)), b_acc, b_mr)
    for comp in ("native", "matched"):
        for A, B in itertools.combinations(REFS, 2):
            if (comp, A) in store and (comp, B) in store:
                r = pairs[(ls, comp, A, B)]; n_pairs += 1
                for i, name in ((0, "donor_equal_accuracy"), (1, "macro_recall")):
                    lo, hi = np.quantile(store[(comp, A)][i + 2] - store[(comp, B)][i + 2], [0.025, 0.975], method="linear")
                    cmp(store[(comp, A)][i] - store[(comp, B)][i], float(r["diff_" + name + "_A_minus_B"])); cmp(lo, float(r["diff_" + name + "_ci95_low"])); cmp(hi, float(r["diff_" + name + "_ci95_high"]))
    for A, B in itertools.combinations(REFS, 2):
        if all((c, x) in store for c in ("native", "matched") for x in (A, B)):
            r = pairs[(ls, "matched_minus_native", A, B)]
            for i, name in ((0, "donor_equal_accuracy"), (1, "macro_recall")):
                bd = (store[("matched", A)][i + 2] - store[("matched", B)][i + 2]) - (store[("native", A)][i + 2] - store[("native", B)][i + 2])
                lo, hi = np.quantile(bd, [0.025, 0.975], method="linear")
                cmp((store[("matched", A)][i] - store[("matched", B)][i]) - (store[("native", A)][i] - store[("native", B)][i]), float(r["diff_" + name + "_A_minus_B"]))
                cmp(lo, float(r["diff_" + name + "_ci95_low"])); cmp(hi, float(r["diff_" + name + "_ci95_high"]))
out = dict(status="PASS_NUMERICAL_REPLAY_ONLY", fits_replayed=n_fits, pair_contrasts_replayed=n_pairs, values_compared=checked, largest_absolute_discrepancy=worst,
           verifier_sha256=digest(os.path.abspath(__file__)), metrics_sha256=digest(os.path.join(SCORE, "metrics_long.tsv")), pairwise_sha256=digest(os.path.join(SCORE, "pairwise_contrasts.tsv")),
           scope="recomputes metrics and intervals from saved predictions; does not refit classifiers")
with open(os.path.join(SCORE, "INDEPENDENT_REPLAY.json"), "x") as f: json.dump(out, f, indent=1)
print(json.dumps(out, indent=1))

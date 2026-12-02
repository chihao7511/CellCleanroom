#!/usr/bin/env python
"""B2 pre-freeze self-test of the scoring and replay code on RANDOM predictions (seeded label draws, no classifier, no
expression): exercises 05_score.py and 06_independent_replay.py on the real manifests. Output goes to results/selftest_random/.
Usage: python -I 00_selftest_scoring.py"""
import os, sys, json, subprocess
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from b2_common import *
root = B2 / "results/selftest_random"; pred = root / "predictions"; pred.mkdir(parents=True, exist_ok=False)
panels = json.load(open(B2 / "results/panels/PANELS.json")); rng = np.random.default_rng(1)
idx = {(p["label_set"], p["composition"], p["reference"]): p for p in panels["panels"]}
for ls, labels in LABELSETS.items():
    q = pd.read_csv(B2 / "results/panels" / panels["composition"][ls]["query"]["manifest"], dtype=str)
    for (l2, comp, ref), p in idx.items():
        if l2 != ls: continue
        f = q[["cell_id", "donor", "assay"]].copy(); f["y_true"] = q.label.to_numpy()
        f["y_pred"] = np.where(rng.random(len(f)) < 0.5, f.y_true, rng.choice(labels, len(f)))
        f.to_csv(pred / ("%s_%s_%s__query.csv.gz" % (ls, comp, ref)), index=False)
        if comp == "native":
            for other in REFERENCES:
                if other == ref: continue
                m = pd.read_csv(B2 / "results/panels" / idx[(ls, "native", other)]["manifest"], dtype=str)
                g = m[["cell_id", "donor", "assay"]].copy(); g["y_true"] = m.label.to_numpy(); g["y_pred"] = rng.choice(labels, len(g))
                g.to_csv(pred / ("%s_native_%s__target_%s.csv.gz" % (ls, ref, other)), index=False)
here = os.path.dirname(os.path.abspath(__file__)); py = sys.executable
subprocess.run([py, "-I", os.path.join(here, "05_score.py"), "--pred-dir", str(pred), "--out-dir", str(root / "scores")], check=True)
subprocess.run([py, "-I", os.path.join(here, "06_independent_replay.py"), "--pred-dir", str(pred), "--score-dir", str(root / "scores")], check=True)
print("SELFTEST_SCORING_OK (random predictions; numbers are meaningless)")

"""E1 independent replay of a few reduced-size units (verification only; adds no result and changes none).

For each cohort, fold 0, expression and Geneformer, the units lr__donors-1of8__o00 and lr__cells-0125__o03 are
refitted by code that shares nothing with e1_task.py / e1_common.train_mask except the pinned kernels: the
training subset is rebuilt here directly from the protocol text (SHA-256 ranks), features and classifier follow
workstream D's run_fold. Predictions must equal the stored E1 unit exactly (one numerical thread, as in the grid).
Run only after the grid has finished (one CPU of the E1 set). Writes results/verify/REPLAY_CHECK_<utc>.json.
"""
import os
import sys
for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"
os.sched_setaffinity(0, {160})
sys.dont_write_bytecode = True
import hashlib
import math
import warnings
from datetime import datetime, timezone
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e1_common as c


def h(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def subset(cohort, a, fold, kind):
    query = (a.donor_fold == fold).to_numpy()
    train = ~query
    if kind == "donors":                                     # first ceil(n/8) training donors of order 0
        donors = sorted(set(a.donor_id[train]))
        ranked = sorted(donors, key=lambda d: (h(f"E1-donor-order|{cohort}|fold{fold}|order0|{d}"), d))
        keep = set(ranked[:math.ceil(len(donors) / 8)])
        return train & a.donor_id.isin(keep).to_numpy(), query, "lr__donors-1of8__o00"
    keep = np.zeros(len(a), dtype=bool)                      # first 125 cells of every training donor, order 3
    for donor, rows in a[train].groupby("donor_id"):
        ranked = sorted(rows.cell_id, key=lambda cell: (h(f"E1-cell-order|{cohort}|order3|{cell}"), cell))[:125]
        keep |= a.cell_id.isin(set(ranked)).to_numpy()
    return keep, query, "lr__cells-0125__o03"


def main():
    k = c.kernels()
    rows = []
    for cohort in c.COHORT_ORDER:
        cfg = c.COHORTS[cohort]
        a = pd.read_csv(cfg["assignments"], keep_default_na=False)
        y = a[cfg["label"]].astype(str).to_numpy()
        universe = np.array(sorted(set(y)))
        x = ad.read_h5ad(cfg["counts"]).X.tocsr()
        if cfg["cast_counts_float64"]:
            x = x.astype(np.float64)
        for rep in ("expression", "geneformer"):
            z = None if rep == "expression" else np.asarray(np.load(c.embedding_path(cohort, rep)), dtype=np.float64)
            for kind in ("donors", "cells"):
                train, query, unit = subset(cohort, a, 0, kind)
                features = k.core().count_features(x, k.core().select_panel(x, train, 1000)) if z is None else z
                scaler = StandardScaler(**k.environment()["scaler_parameters"]).fit(features[train])
                model = LogisticRegression(**k.environment()["classifier_parameters"])
                with warnings.catch_warnings(), threadpool_limits(limits=1):
                    warnings.simplefilter("ignore")
                    model.fit(scaler.transform(features[train]), y[train])
                    pred = model.predict(scaler.transform(features[query]))
                npz, marker = c.unit_paths(cohort, rep, 0, unit)
                mine = universe[np.load(npz)["pred"]]
                m = c.read(marker)
                rows.append(dict(cohort=cohort, representation=rep, fold=0, unit=unit, train_cells=int(train.sum()),
                    e1_train_cells=m["train_cells"], query_cells=int(query.sum()), prediction_mismatches=int((mine != pred).sum()),
                    identical=bool((mine == pred).all()), iterations=int(model.n_iter_.max()), e1_iterations=m["iterations"]))
                print(rows[-1], flush=True)
    out = c.owned(c.E1 / "results/verify")
    out.mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    c.write_new(out / f"REPLAY_CHECK_{stamp}.json", dict(utc=c.now(), status="PASS" if all(r["identical"] for r in rows) else "FAIL",
                units=rows, code_sha256=c.sha(Path(__file__))))


if __name__ == "__main__":
    main()

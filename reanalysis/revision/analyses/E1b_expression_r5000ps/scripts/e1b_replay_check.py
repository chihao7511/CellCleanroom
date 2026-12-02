"""E1b independent replay of reduced-size units (verification only; planned in the protocol).

For each cohort that passed the gate, fold 0, the units lr__donors-1of8__o00 and lr__cells-0125__o03 of the new arm
are refitted by code that shares nothing with e1b_task.py except the pinned kernels: the training subset is rebuilt
from the E1 protocol text (SHA-256 ranks) and the features follow E2's run_unit.py literally (features of all
cells, then row selection). Predictions must equal the stored unit exactly.
Writes results/verify/REPLAY_CHECK_<utc>.json.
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
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e1b_common as b
e1 = b.e1


def h(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def subset(cohort, a, fold, kind):
    query = (a.donor_fold == fold).to_numpy()
    train = ~query
    if kind == "donors":
        donors = sorted(set(a.donor_id[train]))
        ranked = sorted(donors, key=lambda d: (h(f"E1-donor-order|{cohort}|fold{fold}|order0|{d}"), d))
        keep = set(ranked[:math.ceil(len(donors) / 8)])
        return train & a.donor_id.isin(keep).to_numpy(), query, "lr__donors-1of8__o00"
    keep = np.zeros(len(a), dtype=bool)
    for donor, rows in a[train].groupby("donor_id"):
        ranked = sorted(rows.cell_id, key=lambda cell: (h(f"E1-cell-order|{cohort}|order3|{cell}"), cell))[:125]
        keep |= a.cell_id.isin(set(ranked)).to_numpy()
    return keep, query, "lr__cells-0125__o03"


def main():
    k = e1.kernels()
    rows = []
    for cohort in b.COHORT_ORDER:
        gate = b.gate_dir(cohort) / "GATE.json"
        if not gate.exists() or b.read(gate)["status"] != "PASS":
            continue
        cfg = e1.COHORTS[cohort]
        a = pd.read_csv(cfg["assignments"], keep_default_na=False)
        y = a[cfg["label"]].astype(str).to_numpy()
        universe = np.array(sorted(set(y)))
        x = ad.read_h5ad(cfg["counts"]).X.tocsr()
        if cfg["cast_counts_float64"]:
            x = x.astype(np.float64)
        for kind in ("donors", "cells"):
            train, query, unit = subset(cohort, a, 0, kind)
            with warnings.catch_warnings(), threadpool_limits(limits=1):
                warnings.simplefilter("ignore")
                panel = k.core().select_panel(x, train, b.N_PANEL[cohort])
                feats = k.core().count_features(x, panel)
                scaler = StandardScaler(**k.environment()["scaler_parameters"]).fit(feats[train])
                tx, qx = scaler.transform(feats[train]), scaler.transform(feats[query])
                pca = PCA(n_components=50, svd_solver="covariance_eigh").fit(tx)
                ztr, zq = pca.transform(tx), pca.transform(qx)
                pc_scaler = StandardScaler(**k.environment()["scaler_parameters"]).fit(ztr)
                model = LogisticRegression(**k.environment()["classifier_parameters"])
                model.fit(pc_scaler.transform(ztr), y[train])
                pred = model.predict(pc_scaler.transform(zq))
            npz, marker = b.unit_paths(cohort, 0, unit)
            mine = universe[np.load(npz)["pred"]]
            m = b.read(marker)
            rows.append(dict(cohort=cohort, fold=0, unit=unit, train_cells=int(train.sum()), e1b_train_cells=m["train_cells"],
                query_cells=int(query.sum()), prediction_mismatches=int((mine != pred).sum()), identical=bool((mine == pred).all()),
                iterations=int(model.n_iter_.max()), e1b_iterations=m["iterations"]))
            print(rows[-1], flush=True)
            del feats, tx, qx
    out = b.owned(b.B / "results/verify")
    out.mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    b.write_new(out / f"REPLAY_CHECK_{stamp}.json", dict(utc=b.now(), status="PASS" if rows and all(r["identical"] for r in rows) else "FAIL",
                units=rows, code_sha256=b.sha(Path(__file__))))


if __name__ == "__main__":
    main()

"""E1b plumbing test on E1's SYNTHETIC cohort (random numbers only; no study data are read).

reference: an E2-style full-size fit of the synthetic cohort written by a literal transcription of E2's run_unit.py
           (features of all cells, then row selection) -> results/synthetic/e2_reference/
run:       E1b worker (gate phase) -> e1b_gate.py -> worker (grid phase) -> e1b_score.py
Everything is written under results/synthetic/. Usage: 02_synthetic_test.py <reference|run>
"""
import os
import sys
for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"
os.sched_setaffinity(0, {160})
sys.dont_write_bytecode = True
import json
import subprocess
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e1b_common as b
e1 = b.e1
import e1_scoring as s


def reference():
    import anndata as ad
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from threadpoolctl import threadpool_limits
    k = e1.kernels()
    cfg = e1.COHORTS["synth"]
    a = pd.read_csv(cfg["assignments"], keep_default_na=False)
    x = ad.read_h5ad(cfg["counts"]).X.tocsr()
    y = a.label.to_numpy(dtype=str)
    parts = []
    for fold in b.FOLDS:
        query = a.donor_fold.to_numpy() == fold
        train = ~query
        with threadpool_limits(limits=1), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            panel = k.core().select_panel(x, train, b.N_PANEL["synth"])
            feats = k.core().count_features(x, panel)
            scaler = StandardScaler(**k.environment()["scaler_parameters"]).fit(feats[train])
            tx, qx = scaler.transform(feats[train]), scaler.transform(feats[query])
            pca = PCA(n_components=50, svd_solver="covariance_eigh").fit(tx)
            ztr, zq = pca.transform(tx), pca.transform(qx)
            pc_scaler = StandardScaler(**k.environment()["scaler_parameters"]).fit(ztr)
            ptx, pqx = pc_scaler.transform(ztr), pc_scaler.transform(zq)
            model = LogisticRegression(**k.environment()["classifier_parameters"]).fit(ptx, y[train])
            pred = model.predict(pqx)
        folder = b.owned(b.e2_fit("synth", fold))
        folder.mkdir(parents=True)
        rows = a.loc[query, ["cell_id", "donor_id"]].copy()
        rows["true_label"], rows["prediction"] = y[query], pred
        rows["eligible"] = np.isin(y[query], model.classes_).astype(int)
        rows.to_csv(folder / "predictions.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
        (folder / "COMPLETE.json").write_text(json.dumps(dict(outputs={"predictions.csv.gz": b.sha(folder / "predictions.csv.gz")},
            train_cells=int(train.sum()), iterations=int(model.n_iter_.max()), threads=1,
            training_ids_sha256=b.ordered_digest(a.loc[train, "cell_id"]), panel_sha256=b.array_digest(np.asarray(panel, dtype=np.int64)),
            training_features_sha256=b.array_digest(ptx), pca_explained_variance_ratio_sum=float(pca.explained_variance_ratio_.sum()))))
        parts.append(rows)
    frame = pd.concat(parts).set_index("cell_id").loc[a.cell_id].reset_index()
    ctx = s.Context("synth", e1.load_assignments("synth"))
    code = {label: i for i, label in enumerate(ctx.universe)}
    sc = ctx.donor_scores(np.array([code[v] for v in frame.prediction]), frame.eligible.to_numpy().astype(bool))
    out = {}
    for name, col in (("macro_recall", "macro_all"), ("accuracy", "acc_all")):
        e = ctx.summarize(sc[col])
        out[name] = dict(estimate=e["estimate"], ci_low=e["low"], ci_high=e["high"])
    (b.SYN / "e2_reference/summary.json").write_text(json.dumps(out))
    print("reference written", out)


def run():
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    (b.SYN / "logs").mkdir(parents=True, exist_ok=True)

    def pool(phase):
        procs = []
        for fold, cpu in zip(b.FOLDS, b.CPUS):
            log = (b.SYN / "logs" / f"{phase}__fold{fold}.log").open("a")
            procs.append(subprocess.Popen([b.PY, "-B", str(b.HERE / "e1b_task.py"), "synth", str(fold), phase, str(cpu)],
                                          stdout=log, stderr=subprocess.STDOUT, env=env))
        for p in procs:
            assert p.wait() == 0, "synthetic worker failed"

    pool("gate")
    subprocess.run([b.PY, "-B", str(b.HERE / "e1b_gate.py"), "synth"], check=True, env=env)
    pool("grid")
    subprocess.run([b.PY, "-B", str(b.HERE / "e1b_score.py"), str(b.SYN / "tables"), "synth"], check=True, env=env)
    print("synthetic plumbing test finished")


if __name__ == "__main__":
    {"reference": reference, "run": run}[sys.argv[1]]()

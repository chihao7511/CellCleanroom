"""E1 plumbing test on a SYNTHETIC cohort (random numbers only; no study data are read).

Steps: make (synthetic assignments, counts, embeddings, bootstrap draws) -> reference (full-size fits written by an
independent transcription of workstream D's run_fold/fit_level, plus a summary from the pinned endpoint function)
-> the E1 worker (gate phase) -> e1_gate.py -> E1 worker (grid phase) -> e1_score.py.
Everything is written under results/synthetic/. Usage: 02_synthetic_test.py <make|reference|run>
"""
import os
import sys
for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "2"
os.sched_setaffinity(0, {160, 161})
sys.dont_write_bytecode = True
import json
import subprocess
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e1_common as c

SYN = c.SYN
N_DONORS, PER, GENES, LABELS = 12, 200, 1500, 12


def make():
    import anndata as ad
    import scipy.sparse as sp
    SYN.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(1)
    p = 1.0 / np.arange(1, LABELS + 1) ** 1.6
    p /= p.sum()
    rows = []
    for d in range(N_DONORS):
        for i in range(PER):
            rows.append(dict(cell_id=f"c{d:02d}_{i:03d}", donor_id=f"D{d:02d}", label=f"type{rng.choice(LABELS, p=p):02d}", donor_fold=d % 4))
    a = pd.DataFrame(rows).sample(frac=1, random_state=0).reset_index(drop=True)
    a.to_csv(SYN / "assignments.csv", index=False)
    lab = a.label.str[4:].astype(int).to_numpy()
    donor = a.donor_id.str[1:].astype(int).to_numpy()
    rates = np.exp(rng.normal(size=(LABELS, GENES)) * 0.6 + rng.normal(size=GENES) * 1.0 - 1.5)
    shift = np.exp(rng.normal(size=(N_DONORS, GENES)) * 0.3)
    x = rng.poisson(rates[lab] * shift[donor]).astype(np.float32)
    x[:, 0] += 1                                             # no zero-count cell
    adata = ad.AnnData(sp.csr_matrix(x), obs=pd.DataFrame(index=a.cell_id.tolist()), var=pd.DataFrame(index=[f"g{i}" for i in range(GENES)]))
    adata.write_h5ad(SYN / "counts.h5ad")
    entry = dict(assignments_sha256=c.sha(SYN / "assignments.csv"), counts_sha256=c.sha(SYN / "counts.h5ad"), embeddings={})
    for rep, (model, dim) in c.MODEL_OF.items():
        means = rng.normal(size=(LABELS, dim)) * 0.25
        z = means[lab] + rng.normal(size=(N_DONORS, dim))[donor] * 0.15 + rng.normal(size=(len(a), dim))
        z = (z / np.linalg.norm(z, axis=1, keepdims=True)).astype(np.float32)
        inv = SYN / "jobs" / model / "invocations/a0"
        inv.mkdir(parents=True)
        np.save(inv / "embedding.npy", z)
        (inv / "embedding_cell_ids.txt").write_text("\n".join(a.cell_id) + "\n")
        (inv / "COMPLETE.json").write_text(json.dumps(dict(output_sha256={"embedding.npy": c.sha(inv / "embedding.npy")})))
        digest = c.sha(inv / "COMPLETE.json")
        (inv.parents[1] / "COMPLETE.json").write_text(json.dumps(dict(invocation=str(inv), completion_sha256=digest)))
        (inv.parents[1] / "VERIFIED.json").write_text(json.dumps(dict(completion_sha256=digest)))
        entry["embeddings"][rep] = dict(sha256=c.sha(inv / "embedding.npy"))
    donors = sorted(a.donor_id.unique())
    w = np.random.default_rng(7).multinomial(len(donors), np.full(len(donors), 1 / len(donors)), size=c.BOOT_DRAWS).astype(np.int16)
    np.savez_compressed(SYN / "weights.npz", donors=np.array(donors), weights=w)
    entry["weights_sha256"] = c.sha(SYN / "weights.npz")
    (SYN / "INPUTS.json").write_text(json.dumps(dict(synth=entry), indent=1))
    print("made", len(a), a.label.value_counts().to_dict())


def reference():
    """Independent transcription of workstream D's run_fold/fit_level (two numerical threads)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from threadpoolctl import threadpool_limits
    import anndata as ad
    k = c.kernels()
    a = pd.read_csv(SYN / "assignments.csv", keep_default_na=False)
    x = ad.read_h5ad(SYN / "counts.h5ad").X.tocsr()
    y = a.label.to_numpy(dtype=str)
    frames = {}
    for rep in c.REPS:
        parts = []
        for fold in c.FOLDS:
            query = a.donor_fold.to_numpy() == fold
            train = ~query
            if rep == "expression":
                panel = k.core().select_panel(x, train, 1000)
                features = k.core().count_features(x, panel)
            else:
                panel = np.array([], dtype=np.int64)
                features = np.asarray(np.load(SYN / "jobs" / c.MODEL_OF[rep][0] / "invocations/a0/embedding.npy"), dtype=np.float64)
            scaler = StandardScaler(**k.environment()["scaler_parameters"]).fit(features[train])
            tx, qx = scaler.transform(features[train]), scaler.transform(features[query])
            model = LogisticRegression(**k.environment()["classifier_parameters"])
            with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=2):
                warnings.simplefilter("always")
                model.fit(tx, y[train])
                pred = model.predict(qx)
            folder = SYN / "stored" / rep / f"donor{fold}"
            folder.mkdir(parents=True)
            rows = a.loc[query, ["cell_id", "donor_id"]].copy()
            rows["batch_id"] = rows.donor_id
            rows["true_label"], rows["prediction"] = y[query], pred
            rows["eligible"] = np.isin(y[query], model.classes_).astype(int)
            rows.to_csv(folder / "predictions.csv", index=False)
            np.savez_compressed(folder / "parameters.npz", panel=panel, mean=scaler.mean_, scale=scaler.scale_, coef=model.coef_,
                                intercept=model.intercept_, classes=model.classes_.astype(str))
            (folder / "STARTED.json").write_text(json.dumps(dict(training_ids_sha256=c.ordered_digest(a.loc[train, "cell_id"]),
                                                                  training_features_sha256=c.array_digest(tx))))
            (folder / "COMPLETE.json").write_text(json.dumps(dict(outputs={"predictions.csv": c.sha(folder / "predictions.csv")},
                iterations=int(model.n_iter_.max()), converged=not caught, train_cells=int(train.sum()))))
            parts.append(rows)
        frames[rep] = pd.concat(parts).set_index("cell_id").loc[a.cell_id].reset_index()
    w = np.load(SYN / "weights.npz")
    donors = [str(d) for d in w["donors"]]
    endpoint = k.skin_statistics().endpoint
    records = []
    for rep in c.REPS:
        records.append(dict(kind="endpoint", method=rep, level="label", split="donor", stratum="all", values=endpoint(frames[rep], None, w["weights"], donors)))
        if rep != "expression":
            records.append(dict(kind="method_minus_expression", method=rep, level="label", split="donor", stratum="all",
                                values=endpoint(frames[rep], frames["expression"], w["weights"], donors)))
    (SYN / "stored/summary.json").write_text(json.dumps(records, indent=1))
    entry = c.read(SYN / "INPUTS.json")
    entry["synth"]["stored_summary_sha256"] = c.sha(SYN / "stored/summary.json")
    entry["synth"]["stored_fits"] = {rep: {str(f): dict(predictions_sha256=c.sha(SYN / "stored" / rep / f"donor{f}" / "predictions.csv"))
                                           for f in c.FOLDS} for rep in c.REPS}
    (SYN / "INPUTS.json").write_text(json.dumps(entry, indent=1))
    print("reference fits written")


def run():
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    (SYN / "logs").mkdir(exist_ok=True)

    def pool(phase, width):
        tasks = [(rep, fold) for rep in c.REPS for fold in c.FOLDS]
        cpus = list(c.CPUS)
        active = []
        while tasks or active:
            for item in list(active):
                if item[0].poll() is not None:
                    assert item[0].returncode == 0, item[2]
                    cpus.extend(item[1])
                    active.remove(item)
            while tasks and len(cpus) >= width:
                rep, fold = tasks.pop(0)
                mine, cpus = cpus[:width], cpus[width:]
                log = SYN / "logs" / f"{phase}__{rep}__fold{fold}.log"
                active.append((subprocess.Popen([c.PY, "-B", str(c.HERE / "e1_task.py"), "synth", rep, str(fold), phase, ",".join(map(str, mine)), str(width)],
                                                stdout=log.open("a"), stderr=subprocess.STDOUT, env=env), mine, str(log)))
            import time
            time.sleep(1)

    pool("gate", 2)
    subprocess.run([c.PY, "-B", str(c.HERE / "e1_gate.py"), "synth"], check=True, env=env)
    pool("grid", 1)
    subprocess.run([c.PY, "-B", str(c.HERE / "e1_score.py"), str(SYN / "tables"), "synth"], check=True, env=env)
    print("synthetic plumbing test finished")


if __name__ == "__main__":
    {"make": make, "reference": reference, "run": run}[sys.argv[1]]()

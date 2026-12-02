"""Independent replay of selected masked E3 fits and endpoints (no fit, no pinned kernel, no use of e3_task code).

(1) For one fold of every cohort x mask x configuration (primary variant) and of the scGPT sensitivity arms, the
    masked features are rebuilt with plain row-by-row numpy code (keep a count only if its gene is in the cell's
    mask; library total = sum of the kept counts, or of all counts for the sensitivity variant), the stored
    parameters (panel, scalers, PCA, coefficients) are applied, and the labels are compared with the stored
    predictions.
(2) The same arms are rescored with a pandas group-by implementation and compared with results/tables/arms_long.tsv.
Writes results/verify/REPLAY_CHECK.json once.
"""
import os, sys
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np, pandas as pd, scipy.sparse as sp
sys.path.insert(0, str(Path(__file__).resolve().parent))
import e3common as c


def main():
    rows, cells = [], []
    table = pd.read_csv(c.RESULTS / "tables/arms_long.tsv", sep="\t")
    for cohort, cfg in c.COHORTS.items():
        a, x, _ = c.load_inputs(cohort)
        level = cfg["fine"]
        for model in c.MODELS:
            mask = sp.load_npz(c.mask_path(cohort, model)).tocsr()
            for variant in (("masked_totals", "unmasked_totals") if model == "scgpt_cp" else ("masked_totals",)):
                for config, fold in (("P", 1), ("S", 3)):
                    arm = f"{model}-{variant}"
                    frames = [pd.read_csv(c.FITS / cohort / arm / config / f"fold{f}" / level / "predictions.csv.gz", keep_default_na=False) for f in range(4)]
                    folder = c.FITS / cohort / arm / config / f"fold{fold}" / level
                    z = np.load(folder / "parameters.npz")
                    panel = z["panel"]
                    position = np.full(x.shape[1], -1); position[panel] = np.arange(len(panel))
                    query = np.flatnonzero(a.donor_fold.to_numpy() == fold)
                    f = np.zeros((len(query), len(panel)))
                    for i, cell in enumerate(query):
                        cols, vals = x.indices[x.indptr[cell]:x.indptr[cell + 1]], x.data[x.indptr[cell]:x.indptr[cell + 1]].astype(np.float64)
                        keep = np.isin(cols, mask.indices[mask.indptr[cell]:mask.indptr[cell + 1]])
                        total = vals[keep].sum() if variant == "masked_totals" else vals.sum()
                        cols, vals = cols[keep], vals[keep]
                        inside = position[cols] >= 0
                        f[i, position[cols[inside]]] = np.log1p(vals[inside] * 10000.0 / total)
                    if config == "P":
                        f = (f - z["mean"]) / z["scale"]
                    else:
                        f = ((f - z["gene_mean"]) / z["gene_scale"] - z["pca_mean"]) @ z["pca_components"].T
                        f = (f - z["pc_mean"]) / z["pc_scale"]
                    pred = z["classes"][np.argmax(f @ z["coef"].T + z["intercept"], axis=1)]
                    p = frames[fold]
                    rows.append(dict(cohort=cohort, mask=model, library_size=variant, configuration=config, fold=fold, query_cells=len(query),
                        replay_mismatches=int((pred != p.prediction.astype(str).to_numpy()).sum()),
                        cell_order_identical=p.cell_id.tolist() == a.cell_id.to_numpy()[query].tolist()))
                    fr = pd.concat(frames)
                    assert fr.cell_id.is_unique and len(fr) == len(a)
                    fr["ok"] = (fr.true_label.astype(str) == fr.prediction.astype(str)).astype(float)
                    macro = fr.groupby(["donor_id", "true_label"]).ok.mean().groupby("donor_id").mean().mean()
                    acc = fr.groupby("donor_id").ok.mean().mean()
                    t = table[(table.cohort == cohort) & (table.label_level == level) & (table["mask"] == model) & (table.library_size == variant)
                              & (table.arm == config)].set_index("endpoint").estimate
                    cells.append(dict(cohort=cohort, mask=model, library_size=variant, configuration=config, macro_recall_independent=float(macro),
                        macro_recall_table=float(t["macro_recall"]), accuracy_independent=float(acc), accuracy_table=float(t["accuracy"]),
                        max_abs_difference=float(max(abs(macro - t["macro_recall"]), abs(acc - t["accuracy"])))))
                    print(rows[-1], cells[-1]["max_abs_difference"], flush=True)
    ok = all(r["replay_mismatches"] == 0 and r["cell_order_identical"] for r in rows) and all(r["max_abs_difference"] < 1e-12 for r in cells)
    c.write_new(c.RESULTS / "verify/REPLAY_CHECK.json", dict(utc=c.now(), status="PASS" if ok else "DIFFERENCES_FOUND", fits_replayed=len(rows),
        total_replay_mismatches=sum(r["replay_mismatches"] for r in rows), arms_rescored=len(cells), fits=rows, arms=cells, code_sha256=c.sha(__file__)))
    print("PASS" if ok else "DIFFERENCES_FOUND", len(rows), sum(r["replay_mismatches"] for r in rows), max(r["max_abs_difference"] for r in cells))


if __name__ == "__main__":
    main()

"""Independent replay of selected E2 fits and endpoints (no fit, no pinned kernel).

(1) For a few fits per cohort, the stored parameters (gene panel, gene mean/scale, PCA components, PC mean/scale,
    coefficients) are applied to features rebuilt here from the raw counts with plain dense numpy code, and the
    resulting labels are compared with the stored out-of-fold predictions.
(2) For the same design cells, the equal-donor macro recall and accuracy are recomputed with a pandas group-by
    implementation and compared with results/tables/cells_long.tsv.
Writes results/verification/REPLAY.json once.
"""
import os, sys
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import e2common as c

CHECK = [("log1p_cp10k", "R1000", "G"), ("log1p_cp10k", "R1000", "Ps"), ("log1p_cp10k", "R5000", "Ps"), ("raw", "L1000", "G"),
         ("log1p_raw", "R5000", "Pu"), ("cp10k", "L5000", "Ps")]


def dense_features(x, panel, norm, totals):
    sub = np.asarray(x[:, panel].todense(), dtype=np.float64)
    if "cp10k" in norm:
        sub = sub * (10000.0 / totals)[:, None]
    return np.log1p(sub) if norm.startswith("log1p") else sub


def main():
    out, rows, cells = c.RESULTS / "verification", [], []
    table = pd.read_csv(c.RESULTS / "tables/cells_long.tsv", sep="\t")
    for cohort, cfg in c.COHORTS.items():
        a, x, _ = c.load_inputs(cohort)
        totals = np.asarray(x.sum(axis=1)).ravel()
        level = cfg["fine"]
        for norm, sel, rep in CHECK:
            frames = []
            for fold in range(4):
                folder = c.FITS / cohort / "grid" / c.spec_name(norm, sel) / f"fold{fold}" / rep / level
                p = pd.read_csv(folder / "predictions.csv.gz", keep_default_na=False)
                frames.append(p)
                if fold != (0 if rep == "G" else 2):
                    continue
                z = np.load(folder / "parameters.npz")
                query = a.donor_fold.to_numpy() == fold
                f = dense_features(x[query], z["panel"], norm, totals[query])
                if rep == "G":
                    f = (f - z["mean"]) / z["scale"]
                else:
                    if rep == "Ps":
                        f = (f - z["gene_mean"]) / z["gene_scale"]
                    f = (f - z["pca_mean"]) @ z["pca_components"].T
                    f = (f - z["pc_mean"]) / z["pc_scale"]
                pred = z["classes"][np.argmax(f @ z["coef"].T + z["intercept"], axis=1)]
                rows.append(dict(cohort=cohort, level=level, normalization=norm, gene_selection=sel, representation=rep, fold=fold,
                                 query_cells=int(query.sum()), replay_mismatches=int((pred != p.prediction.astype(str).to_numpy()).sum()),
                                 cell_order_identical=p.cell_id.tolist() == a.loc[query, "cell_id"].tolist(),
                                 truth_identical=p.true_label.astype(str).tolist() == a.loc[query, level].astype(str).tolist()))
            f = pd.concat(frames)
            assert f.cell_id.is_unique and len(f) == len(a)
            f["ok"] = (f.true_label.astype(str) == f.prediction.astype(str)).astype(float)
            macro = f.groupby(["donor_id", "true_label"]).ok.mean().groupby("donor_id").mean().mean()
            acc = f.groupby("donor_id").ok.mean().mean()
            t = table[(table.cohort == cohort) & (table.label_level == level) & (table.normalization == norm) & (table.gene_selection == sel)
                      & (table.representation == rep)].set_index("endpoint").estimate
            cells.append(dict(cohort=cohort, level=level, normalization=norm, gene_selection=sel, representation=rep,
                              macro_recall_independent=float(macro), macro_recall_table=float(t["macro_recall"]),
                              accuracy_independent=float(acc), accuracy_table=float(t["accuracy"]),
                              max_abs_difference=float(max(abs(macro - t["macro_recall"]), abs(acc - t["accuracy"])))))
    ok = all(r["replay_mismatches"] == 0 and r["cell_order_identical"] and r["truth_identical"] for r in rows) and all(r["max_abs_difference"] < 1e-12 for r in cells)
    c.write_new(out / "REPLAY.json", dict(utc=c.now(), status="PASS" if ok else "DIFFERENCES_FOUND", fits_replayed=len(rows),
                total_replay_mismatches=sum(r["replay_mismatches"] for r in rows), cells_rescored=len(cells), fits=rows, cells=cells,
                code_sha256=c.sha(__file__)))
    print("PASS" if ok else "DIFFERENCES_FOUND", len(rows), sum(r["replay_mismatches"] for r in rows), max(r["max_abs_difference"] for r in cells))
    for r in rows:
        if r["replay_mismatches"]:
            print(r)


if __name__ == "__main__":
    main()

"""C1 step 06: numerical validation of engineering decision E2 on a fixed 3,000-cell subset, every uncorrected representation.
Only differences between the original and replaced kernel are written (no metric value is reported from here)."""
import os, sys, json, time
for k in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"]:
    os.environ.setdefault(k, "1")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
os.environ["JAX_PLATFORMS"] = "cpu"
import numpy as np
from scib_metrics.utils import silhouette_samples
import c1_fast_silhouette as fs
from c1_common import RES, COHORTS, BASES, load_obs, load_rep


def main(cohort):
    obs = load_obs(cohort); cfg = COHORTS[cohort]
    idx = np.sort(np.random.default_rng(0).choice(cfg["n"], size=3000, replace=False))
    lab = obs[cfg["label_keys"][0]].to_numpy()[idx]; bat = obs[cfg["batch_keys"][0]].to_numpy()[idx]
    rows = []
    for rep in BASES:
        x = load_rep(cohort, rep)[idx].copy()
        for name, y, kw in [("euclidean_nearest_labels", lab, dict(metric="euclidean", between_cluster_distances="nearest")),
                            ("cosine_mean_other_batch", bat, dict(metric="cosine", between_cluster_distances="mean_other"))]:
            fs.uninstall(); t = time.time(); a = silhouette_samples(x, y, **kw); t_orig = time.time() - t
            fs.install(); t = time.time(); b = silhouette_samples(x, y, **kw); t_fast = time.time() - t
            fs.uninstall()
            d = np.abs(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64))
            rows.append(dict(cohort=cohort, representation=rep, dims=int(x.shape[1]), kernel_case=name, n_cells=3000,
                             max_abs_diff_per_cell=float(d.max()), mean_abs_diff_per_cell=float(d.mean()),
                             abs_diff_of_mean=float(abs(a.mean() - b.mean())), seconds_original=round(t_orig, 2),
                             seconds_replaced=round(t_fast, 2), pass_1e4=bool(d.max() <= 1e-4)))
            print(json.dumps(rows[-1]), flush=True)
    out = RES / "validation"; out.mkdir(parents=True, exist_ok=True)
    (out / f"E2_silhouette_kernel_validation_{cohort}.json").write_text(json.dumps(rows, indent=2) + "\n")
    print("E2_VALIDATION_DONE", cohort, "all_pass", all(r["pass_1e4"] for r in rows))


if __name__ == "__main__":
    main(sys.argv[1])

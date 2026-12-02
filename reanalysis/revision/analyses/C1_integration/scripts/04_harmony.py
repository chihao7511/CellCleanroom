"""C1 step 04: Harmony (harmonypy 0.0.10) on one base representation with one batch key. Manuscript hyper-parameters."""
import json, sys, time
import numpy as np, harmonypy
from c1_common import REPS, SEED, HARMONY, COHORTS, load_obs, load_rep, sha


def main(cohort, base, bk):
    t0 = time.time(); out = REPS / cohort; out.mkdir(parents=True, exist_ok=True)
    rep_id = f"{base}__harmony__{bk}"
    obs = load_obs(cohort); x = load_rep(cohort, base)
    assert bk in COHORTS[cohort]["batch_keys"]
    if np.any(np.linalg.norm(x, axis=1) == 0):
        raise ValueError("Zero embedding norm before Harmony")
    meta = obs[[bk]].reset_index(drop=True).copy()
    nclust = min(100, max(2, round(len(x) / 30)))
    options = dict(**HARMONY, nclust=nclust, random_state=SEED, plot_convergence=False, verbose=False)
    model = harmonypy.run_harmony(x.T, meta, [bk], **options)
    z = np.asarray(model.Z_corr.T, dtype=np.float32)
    if z.shape != x.shape or not np.isfinite(z).all():
        raise ValueError("Invalid Harmony result")
    np.save(out / f"{rep_id}.npy", z)
    objective = list(map(float, model.objective_harmony))
    rec = dict(rep_id=rep_id, cohort=cohort, base=base, batch_key=bk, n_batches=int(meta[bk].nunique()), options=options,
               harmonypy=harmonypy.__version__ if hasattr(harmonypy, "__version__") else "0.0.10",
               objective_harmony=objective, iterations_completed=len(objective) - 1,
               converged_by_package_criterion=bool(model.check_convergence(1)),
               correction_l2_mean=float(np.linalg.norm(z - x, axis=1).mean()),
               input_l2_mean=float(np.linalg.norm(x, axis=1).mean()),
               shape=list(z.shape), sha256=sha(out / f"{rep_id}.npy"), labels_used=False, seconds=round(time.time() - t0, 1))
    (out / f"{rep_id}.json").write_text(json.dumps(rec, indent=2) + "\n")
    print("HARMONY_DONE", json.dumps({k: rec[k] for k in ["rep_id", "iterations_completed", "converged_by_package_criterion", "seconds"]}))


if __name__ == "__main__":
    main(*sys.argv[1:4])

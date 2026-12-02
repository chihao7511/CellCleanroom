"""C1 step 05: scVI baseline (scvi-tools, CPU, defaults) on raw counts of the 2,000 PCA HVGs. Runs in envs/C1_scvi.
Self-contained on purpose (does not import c1_common, which targets the metrics env)."""
import hashlib, json, sys, time
from pathlib import Path
import numpy as np

C = Path("/path/to/cellcleanroom_work/work/revision/C1b_integration_lung")
SEED = 20261102


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def main(cohort, bk, threads):
    import torch
    torch.set_num_threads(int(threads)); torch.set_num_interop_threads(1)
    import anndata as ad, scvi
    t0 = time.time(); out = C / "reps" / cohort; rep_id = f"expression_scvi__{bk}"
    scvi.settings.seed = SEED
    scvi.settings.num_threads = int(threads)
    scvi.settings.dl_num_workers = 0
    a = ad.read_h5ad(out / "counts_hvg2000.h5ad")
    pca_rec = json.loads((out / "expression_pca.json").read_text())
    assert sha(out / "counts_hvg2000.h5ad") == pca_rec["counts_hvg2000_sha256"] and a.n_vars == 2000
    ids = a.obs_names.astype(str).tolist()
    scvi.model.SCVI.setup_anndata(a, batch_key=bk)
    model = scvi.model.SCVI(a)
    model.train(accelerator="cpu", devices=1, enable_progress_bar=False)
    z = np.asarray(model.get_latent_representation(), dtype=np.float32)
    assert z.shape[0] == a.n_obs and np.isfinite(z).all() and a.obs_names.astype(str).tolist() == ids
    np.save(out / f"{rep_id}.npy", z)
    hist = {k: [float(x) for x in np.asarray(v).ravel()] for k, v in model.history.items()}
    rec = dict(rep_id=rep_id, cohort=cohort, batch_key=bk, n_batches=int(a.obs[bk].nunique()), seed=SEED, threads=int(threads),
               scvi_tools=scvi.__version__, torch=torch.__version__, accelerator="cpu",
               init_params={k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v))
                            for k, v in model.init_params_.get("non_kwargs", {}).items()},
               epochs_trained=int(len(hist.get("elbo_train", []))), final_elbo_train=hist.get("elbo_train", [None])[-1],
               history=hist, shape=list(z.shape), sha256=sha(out / f"{rep_id}.npy"), labels_used=False,
               seconds=round(time.time() - t0, 1))
    (out / f"{rep_id}.json").write_text(json.dumps(rec, indent=2) + "\n")
    print("SCVI_DONE", json.dumps({k: rec[k] for k in ["rep_id", "epochs_trained", "final_elbo_train", "seconds"]}))


if __name__ == "__main__":
    main(*sys.argv[1:4])

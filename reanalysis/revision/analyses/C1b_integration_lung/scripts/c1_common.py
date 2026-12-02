"""Shared constants/helpers for Workstream C1b (C1 zero-shot batch-integration evaluation applied to the lung cohort).
Copy of C1_integration/scripts/c1_common.py; only the workstream path, the table prefix and the cohort keys differ. See ../PROTOCOL.md."""
import hashlib, json
from pathlib import Path

R = Path("/path/to/cellcleanroom_work/work/as_revision_20261102")
C = R / "revision/C1b_integration_lung"
PREFIX = "C1b"  # file-name prefix of the assembled tables (C1 used "C1")
RES = C / "results"
REPS = C / "reps"
SEED = 20261102
RESAMPLE_SEED_BASE = 20261125
N_RESAMPLES = 20
ENCODERS = ["geneformer_v1", "scgpt_cp", "uce_4l", "uce_33l"]
BASES = ["expression_pca"] + ENCODERS
COHORTS = {
    "lung": dict(batch_keys=["donor_id", "sample"], label_keys=["fine_label", "coarse_label"], donor="donor_id", n=27000),
}
HARMONY = dict(theta=2.0, lamb=1.0, sigma=0.1, tau=0, block_size=0.05, max_iter_harmony=20, max_iter_kmeans=20,
               epsilon_cluster=1e-5, epsilon_harmony=1e-4)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def proof(cohort):
    p = json.loads((RES / "alignment" / f"ALIGNMENT_PROOF_{cohort}.json").read_text())
    assert p["status"] == "PASS_ROW_ALIGNMENT_ALL_FOUR_ENCODERS"
    return p


def load_obs(cohort):
    import pandas as pd
    p = proof(cohort)
    tsv = Path(p["frozen_obs"]["path"])
    assert sha(tsv) == p["frozen_obs"]["sha256"]
    obs = pd.read_csv(tsv, sep="\t", dtype=str, keep_default_na=False)
    assert len(obs) == COHORTS[cohort]["n"]
    return obs


def all_reps(cohort):
    """rep_id -> dict(base, correction, fit_batch_key). 17 per cohort."""
    reps = {b: dict(base=b, correction="none", fit_batch_key=None) for b in BASES}
    for bk in COHORTS[cohort]["batch_keys"]:
        for b in BASES:
            reps[f"{b}__harmony__{bk}"] = dict(base=b, correction="harmony", fit_batch_key=bk)
        reps[f"expression_scvi__{bk}"] = dict(base="expression_counts_hvg2000", correction="scvi", fit_batch_key=bk)
    return reps


def rep_path(cohort, rep_id):
    if rep_id in ENCODERS:
        return Path(proof(cohort)["embeddings"][rep_id]["embedding"])
    return REPS / cohort / f"{rep_id}.npy"


def load_rep(cohort, rep_id):
    import numpy as np
    p = rep_path(cohort, rep_id)
    if rep_id in ENCODERS:  # re-check the frozen file hash on every use
        assert sha(p) == proof(cohort)["embeddings"][rep_id]["embedding_sha256"]
    x = np.load(p, allow_pickle=False)
    assert x.shape[0] == COHORTS[cohort]["n"] and np.isfinite(x).all()
    return np.ascontiguousarray(x, dtype=np.float32)


def resample_donors(cohort, r):
    """Donors kept in resample r (1..N): leave out 25% of donors, uniformly at random, fixed seed."""
    import numpy as np
    donors = sorted(load_obs(cohort)[COHORTS[cohort]["donor"]].unique())
    n_out = int(round(0.25 * len(donors)))
    rng = np.random.default_rng(RESAMPLE_SEED_BASE + r)
    out = set(rng.choice(np.array(donors, dtype=object), size=n_out, replace=False).tolist())
    return [d for d in donors if d not in out], sorted(out)

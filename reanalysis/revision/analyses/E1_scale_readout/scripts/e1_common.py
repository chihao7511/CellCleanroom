"""Workstream E1 (training-size curves and classifier readouts): shared definitions. No fitting here.

Everything that defines the analysis lives in this file (cohorts, grid, seeds, readout settings) so that
PROTOCOL.md can pin it by SHA-256. Scientific kernels (gene panel, CP10K/log1p features, scoring,
bootstrap interval) are NOT rewritten: they are the pinned functions that workstream D's
probe_kernels.py loads from the original skin/HIHA code by SHA-256.
"""
import hashlib
import json
import os
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True                 # never write __pycache__ (also not into workstream D)
HERE = Path(__file__).resolve().parent         # .../revision/E1_scale_readout/scripts
E1 = HERE.parent
REV = E1.parents[1]                            # .../work/as_revision_20261102
PROJECT = REV.parents[1]
PY = str(PROJECT / "venv-geneformer/bin/python")
D_SCRIPTS = REV / "revision/D_lung_encoders/scripts"
D_KERNELS_SHA256 = "94aeeb907453d51c6bc7e5239c73e1ed595e56ce7634a7dee42cbb7731ff6e49"
FITS = E1 / "results/fits"

REPS = ("expression", "geneformer", "scgpt", "uce4", "uce33")
MODEL_OF = {"geneformer": ("geneformer_v1", 256), "scgpt": ("scgpt_cp", 512), "uce4": ("uce_4l", 1280), "uce33": ("uce_33l", 1280)}
FOLDS = (0, 1, 2, 3)

# ---------------------------------------------------------------- grid (fixed in PROTOCOL.md)
N_ORDERS = 10
DONOR_FRACTIONS = ((1, 8), (1, 4), (1, 2), (3, 4))          # of the training donors of a fold; full = 1
CELL_SIZES = {"blood": (125, 250, 500), "lung": (125, 250, 500), "skin": (125, 250, 500, 1000)}   # per training donor; full = all
KNN_STORE = 50
KNN_K = 15
KNN_K_SENS = (5, 50)
PCA_COMPONENTS = 50
MLP = dict(hidden=512, epochs=30, batch=256, lr=1e-3, weight_decay=1e-4, seeds=(0, 1, 2))
BOOT_DRAWS = 5000

_J = REV / "revision/D_lung_encoders"
_S = REV / "skin_annotation_production_v2/runs/skin34k_01"
COHORTS = {
    "lung": dict(
        label="fine_label", cells_per_donor=1000, original_threads=2, cast_counts_float64=False,
        assignments=_J / "data/lung/assignments.csv", counts=_J / "data/lung/lung_counts.h5ad",
        jobs={m: _J / "runs" / ("lung_" + m) for m, _ in MODEL_OF.values()},
        stored_fit=lambda rep, fold: _J / "results/probes/fits" / rep / f"donor{fold}" / "fine_label",
        stored_predictions="predictions.csv", stored_summary=_J / "results/tables/summary.json", stored_kind="records",
        weights=(_J / "results/tables/donor_weights.npz", "weights")),
    "skin": dict(
        label="Cell_type_granular_v2", cells_per_donor=2000, original_threads=2, cast_counts_float64=False,
        assignments=REV / "skin_encoder_bridge_v1/attempt01/master_assignments.csv",
        counts=REV / "skin_encoder_bridge_v1/attempt01/master_counts.h5ad",
        jobs={m: REV / "skin_inference_v1/jobs" / ("skin34k_v1_" + m) for m, _ in MODEL_OF.values()},
        stored_fit=lambda rep, fold: _S / "fits" / rep / f"donor{fold}" / "Cell_type_granular_v2",
        stored_predictions="predictions.csv",
        stored_summary=_S / "sessions/6ed92433bd964091ac34e1330514e693/summary/summary.json", stored_kind="records",
        weights=(_S / "sessions/6ed92433bd964091ac34e1330514e693/summary/weights.npz", "weights")),
    "blood": dict(
        label="AIFI_L3", cells_per_donor=1000, original_threads=4, cast_counts_float64=True,
        assignments=REV / "external_scale_v2/evaluation_freeze/frozen/assignments.csv.gz",
        counts=REV / "external_scale_v2/selected_inputs/hiha_age_sex64_v2/full_counts.h5ad",
        jobs={m: REV / "external_inference_v2/jobs" / ("hiha64k_v1_" + m) for m, _ in MODEL_OF.values()},
        stored_fit=lambda rep, fold: REV / "external_annotation_v2/arms" / rep / "fits" / f"AIFI_L3__donor{fold}",
        stored_predictions="predictions.csv.gz",
        stored_summary=REV / "external_annotation_v2/common_primary/verified_endpoints_and_contrasts.csv", stored_kind="hiha_csv",
        weights=(REV / "external_scale_v2/evaluation_freeze/frozen/uncertainty_weights.npz", "donor_weights")),
}
COHORT_ORDER = ("lung", "skin", "blood")
# Synthetic plumbing cohort (random numbers only; scripts/02_synthetic_test.py). Never part of COHORT_ORDER or of any result.
SYN = E1 / "results/synthetic"
COHORTS["synth"] = dict(
    label="label", cells_per_donor=200, original_threads=2, cast_counts_float64=False,
    assignments=SYN / "assignments.csv", counts=SYN / "counts.h5ad",
    jobs={m: SYN / "jobs" / m for m, _ in MODEL_OF.values()},
    stored_fit=lambda rep, fold: SYN / "stored" / rep / f"donor{fold}", stored_predictions="predictions.csv",
    stored_summary=SYN / "stored/summary.json", stored_kind="records", weights=(SYN / "weights.npz", "weights"))
CELL_SIZES["synth"] = (25, 50, 100)
CPUS = tuple(range(160, 170))                  # the ten CPUs this workstream may use


# ---------------------------------------------------------------- small helpers
def need(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text())


def owned(path):
    path = Path(path).resolve()
    need(path.is_relative_to(E1) and path != E1, "Write outside workstream E1 refused: " + str(path))
    return path


def write_new(path, value):
    """Write-once JSON; raises if the file exists (finished records are never overwritten)."""
    path = owned(path)
    with path.open("x") as f:
        json.dump(value, f, indent=1, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())


def write_status(path, value):
    path = owned(path)
    tmp = path.with_name(path.name + ".tmp-" + uuid.uuid4().hex)
    with tmp.open("x") as f:
        json.dump(value, f, indent=1, allow_nan=False)
        f.write("\n")
    os.replace(tmp, path)


def ordered_digest(values):
    h = hashlib.sha256()
    for value in values:
        data = str(value).encode("utf-8")
        h.update(len(data).to_bytes(8, "big"))
        h.update(data)
    return h.hexdigest()


def array_digest(value):
    """Same digest as workstream D / skin production (dtype, shape, bytes)."""
    import numpy as np
    a = np.ascontiguousarray(value)
    h = hashlib.sha256(json.dumps([str(a.dtype), list(a.shape)]).encode())
    h.update(memoryview(a).cast("B"))
    return h.hexdigest()


def kernels():
    """Workstream D's pinned kernel loader, imported read-only (no bytecode is written)."""
    need(sha(D_SCRIPTS / "probe_kernels.py") == D_KERNELS_SHA256, "Workstream D probe_kernels.py changed")
    if str(D_SCRIPTS) not in sys.path:
        sys.path.append(str(D_SCRIPTS))
    import probe_kernels
    return probe_kernels


def inputs():
    out = read(E1 / "results/INPUTS.json") if (E1 / "results/INPUTS.json").exists() else {}
    if (SYN / "INPUTS.json").exists():
        out.update(read(SYN / "INPUTS.json"))
    return out


def gate_dir(cohort):
    return SYN / "gate" if cohort == "synth" else E1 / "results/gate" / cohort


def protocol_sha(cohort):
    """Refuse to touch study data unless the hashed protocol is unchanged (the synthetic cohort is exempt)."""
    if cohort == "synth":
        return "synthetic-plumbing-test"
    record = read(E1 / "PROTOCOL.sha256.json")
    need(sha(E1 / "PROTOCOL.md") == record["sha256"], "Protocol changed after hashing")
    return record["sha256"]


# ---------------------------------------------------------------- data
def load_assignments(cohort, check=True):
    import pandas as pd
    cfg = COHORTS[cohort]
    if check:
        need(sha(cfg["assignments"]) == inputs()[cohort]["assignments_sha256"], "Assignments changed: " + cohort)
    a = pd.read_csv(cfg["assignments"], keep_default_na=False)
    need(a.cell_id.is_unique and set(a.donor_fold) == set(FOLDS), "Invalid assignments")
    need(a.groupby("donor_id").donor_fold.nunique().eq(1).all(), "Donor leakage in assignments")
    need(a.groupby("donor_id").size().eq(cfg["cells_per_donor"]).all(), "Unexpected cells per donor")
    return a


def load_counts(cohort, a):
    import anndata as ad
    import numpy as np
    cfg = COHORTS[cohort]
    need(sha(cfg["counts"]) == inputs()[cohort]["counts_sha256"], "Counts changed: " + cohort)
    data = ad.read_h5ad(cfg["counts"])
    need(data.obs_names.tolist() == a.cell_id.tolist(), "Counts and assignments differ in order")
    x = data.X.tocsr()
    if cfg["cast_counts_float64"]:           # HIHA production cast the matrix to float64 first; skin/lung kept the source dtype
        x = x.astype(np.float64)
    need(np.isfinite(x.data).all() and (x.data >= 0).all() and (x.data == np.floor(x.data)).all(), "Not raw counts")
    return x


def load_embedding(cohort, rep, a):
    """Stored L2-normalised embedding of the verified invocation, cast to float64 (as in every production probe)."""
    import numpy as np
    model, dimension = MODEL_OF[rep]
    job = Path(COHORTS[cohort]["jobs"][model])
    need((job / "VERIFIED.json").exists(), "Embedding job is not independently verified: " + model)
    marker = read(job / "COMPLETE.json")
    out = job / "invocations" / Path(marker["invocation"]).name
    need(sha(out / "COMPLETE.json") == marker["completion_sha256"], "Embedding completion changed")
    need(read(job / "VERIFIED.json")["completion_sha256"] == marker["completion_sha256"], "Stale embedding verification")
    done = read(out / "COMPLETE.json")
    digest = sha(out / "embedding.npy")
    need(digest == done["output_sha256"]["embedding.npy"] == inputs()[cohort]["embeddings"][rep]["sha256"], "Embedding bytes changed")
    need((out / "embedding_cell_ids.txt").read_text().splitlines() == a.cell_id.tolist(), "Embedding order differs from assignments")
    raw = np.load(out / "embedding.npy", allow_pickle=False, mmap_mode="r")
    need(raw.shape == (len(a), dimension) and raw.dtype.kind == "f" and np.isfinite(raw).all(), "Embedding axes/numerics")
    np.testing.assert_allclose(np.linalg.norm(raw, axis=1), 1, atol=1e-5, rtol=1e-5)
    return np.asarray(raw, dtype=np.float64), dict(source=str(out / "embedding.npy"), sha256=digest)


def embedding_path(cohort, rep):
    job = Path(COHORTS[cohort]["jobs"][MODEL_OF[rep][0]])
    return job / "invocations" / Path(read(job / "COMPLETE.json")["invocation"]).name / "embedding.npy"


def load_weights(cohort, donors):
    import numpy as np
    path, key = COHORTS[cohort]["weights"]
    need(sha(path) == inputs()[cohort]["weights_sha256"], "Bootstrap weights changed: " + cohort)
    w = np.load(path, allow_pickle=False)
    need([str(d) for d in w["donors"].tolist()] == list(donors), "Bootstrap donor order differs")
    weights = w[key]
    need(weights.shape == (BOOT_DRAWS, len(donors)) and (weights.sum(1) == len(donors)).all(), "Bootstrap weights shape")
    return weights


# ---------------------------------------------------------------- nested training subsets
def _rank(strings):
    """Rank by SHA-256 hex digest, ties by the string itself (project convention)."""
    keyed = sorted((hashlib.sha256(s.encode("utf-8")).hexdigest(), s, i) for i, s in enumerate(strings))
    rank = [0] * len(strings)
    for r, (_, _, i) in enumerate(keyed):
        rank[i] = r
    return rank


def donor_order(cohort, fold, order, train_donors):
    donors = sorted(train_donors)
    ranks = _rank([f"E1-donor-order|{cohort}|fold{fold}|order{order}|{d}" for d in donors])
    return [d for _, d in sorted(zip(ranks, donors))]


def n_donors(fraction, total):
    num, den = fraction
    return -(-num * total // den)               # ceil(num/den * total), integer arithmetic


def cell_ranks(cohort, order, a):
    """Within-donor rank of every cell for one order (independent of the fold)."""
    import numpy as np
    keys = [hashlib.sha256(f"E1-cell-order|{cohort}|order{order}|{c}".encode("utf-8")).hexdigest() for c in a.cell_id]
    frame = a[["cell_id", "donor_id"]].assign(key=keys)
    frame = frame.sort_values(["donor_id", "key", "cell_id"], kind="mergesort")
    frame["rank"] = frame.groupby("donor_id").cumcount()
    return frame["rank"].reindex(a.index).to_numpy(dtype=np.int64)


def train_mask(cohort, a, fold, unit, cache=None):
    """Boolean training mask over all cells for one unit; the query set is always the whole held-out fold."""
    import numpy as np
    query = a.donor_fold.to_numpy() == fold
    train = ~query
    if unit["axis"] == "full":
        return train, query
    if unit["axis"] == "donors":
        order = donor_order(cohort, fold, unit["order"], set(a.loc[train, "donor_id"]))
        keep = set(order[:n_donors(unit["fraction"], len(order))])
        return train & a.donor_id.isin(keep).to_numpy(), query
    if unit["axis"] == "cells":
        key = (cohort, unit["order"])
        if cache is None or key not in cache:
            ranks = cell_ranks(cohort, unit["order"], a)
            if cache is not None:
                cache[key] = ranks
        else:
            ranks = cache[key]
        return train & (ranks < unit["size"]), query
    raise ValueError("Unknown axis")


# ---------------------------------------------------------------- units
def units(cohort, rep):
    """Every fit unit of one (cohort, representation, fold) task, in execution order."""
    out = [dict(id="lr__full__gate", readout="lr", axis="full", phase="gate")]
    out.append(dict(id="lr__full__t1", readout="lr", axis="full", phase="grid"))
    for readout in ("knn-std", "knn-conv"):
        out.append(dict(id=readout + "__full", readout=readout, axis="full", phase="grid"))
    for seed in MLP["seeds"]:
        out.append(dict(id=f"mlp__full__s{seed}", readout="mlp", axis="full", seed=seed, phase="grid"))
    for order in range(N_ORDERS):
        for fraction in DONOR_FRACTIONS:
            out.append(dict(id=f"lr__donors-{fraction[0]}of{fraction[1]}__o{order:02d}", readout="lr", axis="donors",
                            fraction=fraction, order=order, phase="grid"))
        for size in CELL_SIZES[cohort]:
            out.append(dict(id=f"lr__cells-{size:04d}__o{order:02d}", readout="lr", axis="cells", size=size, order=order, phase="grid"))
    return out


def unit_paths(cohort, rep, fold, unit_id):
    base = (SYN / "fits" if cohort == "synth" else FITS / cohort) / rep / f"fold{fold}"
    return base / (unit_id + ".npz"), base / (unit_id + ".json")


def tasks():
    return [(c, r, f) for c in COHORT_ORDER for r in REPS for f in FOLDS]

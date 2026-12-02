"""Workstream E1b (post hoc): one more expression arm, `expression_r5000ps`, on the E1 grid. Shared definitions.

Cohorts, folds, nested training subsets, pinned kernels and bootstrap draws are those of workstream E1 and are
imported read-only from E1's e1_common.py (pinned by SHA-256; no bytecode is written). Nothing outside
revision/E1b_expression_r5000ps is ever written.
"""
import hashlib
import json
import os
import sys
import uuid
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent                  # .../revision/E1b_expression_r5000ps/scripts
B = HERE.parent
REV = B.parents[1]                                      # .../work/as_revision_20261102
E1 = REV / "revision/E1_scale_readout"
E2 = REV / "revision/E2_expression_factorial"
E1_PINS = {"e1_common.py": "5f3fff9514533a69fb526a91b849096cf8399fc9fe8a8388fa56aa9a31054cc6",
           "e1_scoring.py": "41d7981dbc7e0a08cb0f06d4932e5864de6e6f58680d8a0d7110c45bdca4f014",
           "e1_score.py": "3f3c12412a778c3b84000287417e9a726166b3b2eec7abb4445e555526316831"}
E1_INPUTS_SHA256 = "fc0b8f34324845fc6c64d2a010750c25b4df0e7fbb07acba7243f02125f0ea94"


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


for _name, _digest in E1_PINS.items():
    if _sha(E1 / "scripts" / _name) != _digest:
        raise ValueError("Workstream E1 code changed: " + _name)
if _sha(E1 / "results/INPUTS.json") != E1_INPUTS_SHA256:
    raise ValueError("Workstream E1 input manifest changed")
sys.path.append(str(E1 / "scripts"))
import e1_common as e1                                   # read-only import: grid, subsets, loaders, kernels

sha, need, now, read, ordered_digest, array_digest = e1.sha, e1.need, e1.now, e1.read, e1.ordered_digest, e1.array_digest
PY = e1.PY
ARM = "expression_r5000ps"
PUBLISHED = "expression"
ENCODERS = ("geneformer", "scgpt", "uce4", "uce33")
SIX = (ARM, PUBLISHED) + ENCODERS
COHORT_ORDER = e1.COHORT_ORDER
FOLDS = e1.FOLDS
CPUS = e1.CPUS                                           # 160-169
N_PANEL = {"lung": 5000, "skin": 5000, "blood": 5000, "synth": 1200}     # synth: plumbing test only (1,500 genes)
N_PCS = 50
PCA_SOLVER = "covariance_eigh"
E2_CELL = "log1p_cp10k-R5000"                            # E2 specification; representation "Ps"
E2_STORED = {"blood": 0.7513849536406179, "skin": 0.625471136002836, "lung": 0.7750733871319087}   # E2 cells_long.tsv
SYN = B / "results/synthetic"
FITS = B / "results/fits"


def owned(path):
    path = Path(path).resolve()
    need(path.is_relative_to(B) and path != B, "Write outside workstream E1b refused: " + str(path))
    return path


def write_new(path, value):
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


def protocol_sha(cohort):
    if cohort == "synth":
        return "synthetic-plumbing-test"
    record = read(B / "PROTOCOL.sha256.json")
    need(sha(B / "PROTOCOL.md") == record["sha256"], "Protocol changed after hashing")
    return record["sha256"]


def gate_dir(cohort):
    return SYN / "gate" if cohort == "synth" else B / "results/gate" / cohort


def e2_fit(cohort, fold):
    """E2's stored fit of cell (log1p_cp10k, R5000, Ps), fine label, donor fold."""
    if cohort == "synth":
        return SYN / "e2_reference" / f"fold{fold}"
    return E2 / "results/fits" / cohort / "grid" / E2_CELL / f"fold{fold}" / "Ps" / e1.COHORTS[cohort]["label"]


def units(cohort):
    """Units of one (cohort, fold) task for the new arm; the subset units carry the unit names of E1."""
    out = [dict(id="lr__full", readout="lr", axis="full", phase="gate", e1_id="lr__full__gate")]
    for readout in ("knn-pcstd", "knn-pcraw"):
        out.append(dict(id=readout + "__full", readout=readout, axis="full", phase="grid", e1_id="lr__full__gate"))
    for seed in e1.MLP["seeds"]:
        out.append(dict(id=f"mlp__full__s{seed}", readout="mlp", axis="full", seed=seed, phase="grid", e1_id="lr__full__gate"))
    for u in e1.units(cohort, PUBLISHED):
        if u["readout"] == "lr" and u["axis"] in ("donors", "cells"):
            out.append(dict(u, phase="grid", e1_id=u["id"]))
    return out


def unit_paths(cohort, fold, unit_id):
    base = (SYN / "fits" if cohort == "synth" else FITS / cohort) / ARM / f"fold{fold}"
    return base / (unit_id + ".npz"), base / (unit_id + ".json")


def e1_training_digests(cohort, fold, e1_id):
    """Ordered training-cell digest stored by E1 for the same unit, for each of its five representations."""
    return {rep: read(e1.unit_paths(cohort, rep, fold, e1_id)[1])["training_ids_sha256"] for rep in e1.REPS}


def tasks():
    return [(c, f) for c in COHORT_ORDER for f in FOLDS]

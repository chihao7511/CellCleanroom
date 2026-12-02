"""Workstream E3 (expression baseline on counts masked to each encoder's per-cell input): paths, design, pinned kernels.

Cohort definitions, helpers and pinned kernels are copied from E2's e2common.py
(sha256 c2d8d501b49ad928dffa8852231480f8f4652b9d78649737988c246a7d81f69b). Everything outside
revision/E3_input_truncation is read-only.
"""
import ast
import hashlib
import json
import os
import sys
import uuid
from collections import Counter
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent            # .../revision/E3_input_truncation/scripts
E = HERE.parent                                   # .../revision/E3_input_truncation
REV = E.parents[1]                                # .../work/as_revision_20261102
PROJECT = REV.parents[1]
E2 = REV / "revision/E2_expression_factorial"    # read-only
SELFTEST = os.environ.get("E3_SELFTEST_ROOT")     # synthetic plumbing test only (scripts/selftest_make.py)
BASE = Path(SELFTEST) if SELFTEST else E          # where PROTOCOL.*, STATUS.json and results/ live
E2REF = (E2 / "cache/selftest_01") if SELFTEST else E2    # E2 results that E3 must reproduce / reads
RESULTS = BASE / "results"
FITS = RESULTS / "fits"
MASKS = RESULTS / "masks"
PY = "python"
PY_SCGPT = "/path/to/cellcleanroom_work/venv-scgpt-repair-v2/bin/python"
PY_UCE = "/path/to/cellcleanroom_work/venv-uce-repair-v2/bin/python"

# ----------------------------------------------------------------------------- design
MODELS = ("geneformer_v1", "scgpt_cp", "uce")                    # mask families (UCE: one mask for both depths)
VARIANTS = ("masked_totals", "unmasked_totals")                  # primary | sensitivity (library size)
CONFIGS = {                                                      # expression configurations fitted on masked counts
    "P": dict(title="published: log1p CP10K, 1,000 raw-variance genes, standardized genes", n_genes=1000, pcs=None,
              e2_spec="log1p_cp10k-R1000", e2_rep="G_t1diag", e2_rep_anchor="G", e2_cell=("log1p_cp10k", "R1000", "G")),
    "S": dict(title="second baseline: log1p CP10K, 5,000 raw-variance genes, standardized, 50 PCs, standardized", n_genes=5000,
              pcs=50, e2_spec="log1p_cp10k-R5000", e2_rep="Ps", e2_rep_anchor=None, e2_cell=("log1p_cp10k", "R5000", "Ps")),
}
ENCODERS = ("geneformer", "scgpt", "uce4", "uce33")
ENCODER_MASK = {"geneformer": "geneformer_v1", "scgpt": "scgpt_cp", "uce4": "uce", "uce33": "uce"}
ENCODER_JOB = {"geneformer_v1": "geneformer_v1", "scgpt_cp": "scgpt_cp", "uce": "uce_4l"}

COHORTS = {
    "blood": dict(
        title="blood (HIHA, 64 donors x 1,000 cells)",
        counts="external_scale_v2/selected_inputs/hiha_age_sex64_v2/full_counts.h5ad",
        counts_sha256="bb317986e53c5135d95745dbb3e36d8fd491e271564cf5dabb337c1ef1cda7a5",
        assignments="external_scale_v2/evaluation_freeze/frozen/assignments.csv.gz",
        assignments_sha256="812f05a72ec94b0a6cb693862fa2a9bf07afcfb5b13293e99f73eda4d60f3e50",
        levels=("AIFI_L3", "AIFI_L2", "AIFI_L1"), fine="AIFI_L3", coarse="AIFI_L1", lineage="AIFI_L1",
        cast_float64_at_load=True, stored_threads=4,
        stored_expression="external_annotation_v2/arms/expression/fits/{level}__donor{fold}",
        stored_predictions="predictions.csv.gz",
        stored_encoder="external_annotation_v2/arms/{method}/fits/{level}__donor{fold}/predictions.csv.gz",
        bootstrap=dict(kind="file", path="external_scale_v2/evaluation_freeze/frozen/uncertainty_weights.npz",
                       sha256="bbdbc8fe770a3f9ded143cecd1d8480f0f3458533e976c9197e2cb5d2f053764"),
        stored_summary="external_annotation_v2/common_primary/verified_endpoints_and_contrasts.csv",
        stored_summary_sha256="91461527e385779add98570c29b2b50e19044e7046555e0adc1e23096a313d97",
        encoder_jobs="external_inference_v2/jobs/hiha64k_v1_{model}",
        inference_receipt="external_inference_v2/inputs/master64k_receipt_v1/input_receipt.json",
        donors=64, cells=64000, genes=32357),
    "skin": dict(
        title="skin (atopic dermatitis atlas, 17 donors x 2,000 cells)",
        counts="skin_encoder_bridge_v1/attempt01/master_counts.h5ad",
        counts_sha256="6b9d439bbb42effe2f66c1a6eef7a7d493589802834e2c6bf14166da390d746d",
        assignments="skin_encoder_bridge_v1/attempt01/master_assignments.csv",
        assignments_sha256="a926394890b94912bcb17539b1ac6a2a9890949721d3730bcfae8b272bb6684a",
        levels=("Cell_type_granular_v2", "Cell_type"), fine="Cell_type_granular_v2", coarse="Cell_type", lineage="Cell_type",
        cast_float64_at_load=False, stored_threads=2,
        stored_expression="skin_annotation_production_v2/runs/skin34k_01/fits/expression/donor{fold}/{level}",
        stored_predictions="predictions.csv",
        stored_encoder="skin_annotation_production_v2/runs/skin34k_01/fits/{method}/donor{fold}/{level}/predictions.csv",
        bootstrap=dict(kind="seed", seed=20261112),
        stored_summary="skin_annotation_production_v2/runs/skin34k_01/sessions/6ed92433bd964091ac34e1330514e693/summary/summary.json",
        stored_summary_sha256="cba1d4aa467fcbaa8f85b6dba7e17b55578a5e9d3780b0c10debcfda340ef3d0",
        earlier_factorial="skin_factorial_execution_v1/runs/skin34k_C1_v1/ledger/fits/{arm}__{level}__donor__{fold}",
        earlier_factorial_summary="skin_factorial_execution_v1/runs/skin34k_C1_v1/report/summary.json",
        earlier_factorial_summary_sha256="b6c37ab00894c69daeb283a73287e32e57bb1ab060a6b79b367a852db237235b",
        encoder_jobs="skin_inference_v1/jobs/skin34k_v1_{model}",
        inference_receipt="skin_encoder_bridge_v1/attempt01/master_receipt.json",
        donors=17, cells=34000, genes=32118),
    "lung": dict(
        title="lung (HLCA core, Banovich_Kropski_2020, 27 donors x 1,000 cells)",
        counts="revision/D_lung_encoders/data/lung/lung_counts.h5ad",
        counts_sha256="b5041b6a3e69c6343c0df5639d14095f24849f595519dc3c539906dab9ce8e9d",
        assignments="revision/D_lung_encoders/data/lung/assignments.csv",
        assignments_sha256="0f4cc7805f103e4c3bef7b3d7dcefb61c54bcd53b84924fee3cc4b57661cf04f",
        levels=("fine_label", "coarse_label"), fine="fine_label", coarse="coarse_label", lineage="ann_level_1",
        cast_float64_at_load=False, stored_threads=2,
        stored_expression="revision/D_lung_encoders/results/probes/fits/expression/donor{fold}/{level}",
        stored_predictions="predictions.csv",
        stored_encoder="revision/D_lung_encoders/results/probes/fits/{method}/donor{fold}/{level}/predictions.csv",
        bootstrap=dict(kind="seed", seed=20261125),
        stored_summary="revision/D_lung_encoders/results/tables/summary.json",
        stored_summary_sha256="bbec56e8c01cb55ede908c95533a28f36a1f3f1219a5b5b555989ab2cac5b6c4",
        encoder_jobs="revision/D_lung_encoders/runs/lung_{model}",
        inference_receipt="revision/D_lung_encoders/data/lung/lung_receipt.json",
        donors=27, cells=27000, genes=27402),
}
if SELFTEST:
    COHORTS = json.loads((E2REF / "COHORTS.json").read_text())

PINS = {
    "external_annotation_v2/core.py": "0736927dcf12190209e0b5e94720ef369161bcf5660103099a389aaa3778c75c",
    "external_annotation_v2/summarize.py": "6d82598154b5ffe3fac1b14023e2a96f46237a6f75c3083fa0a3c2826a1010a1",
    "external_annotation_v2/replay.py": "44b80ceaf6504b5fed9ec9f658afdfebe829f30d68bcfd6fa3710121ad4bbc0a",
    "skin_annotation_production_v2/pipeline.py": "0c49064fb864af9cacfc5014d6ae842652fce8a1c238b2219778fd00d565d211",
    "external_scale_v2/evaluation_freeze/PROBE_ENVIRONMENT.json": "95c7e82d1e953861debd7dac77f8fd75eea857249e27f3790427a860c3f6dfdb",
}


# ----------------------------------------------------------------------------- helpers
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
    if not path.is_relative_to(E) or path == E:
        raise ValueError("Write outside workstream E3 refused: " + str(path))
    return path


def write_new(path, value):
    """Write-once JSON (never overwrites)."""
    path = owned(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())


def write_status(path, value):
    """Atomic replace of a live status file (status only)."""
    path = owned(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp-" + uuid.uuid4().hex)
    with tmp.open("x") as f:
        json.dump(value, f, indent=2, allow_nan=False)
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
    import numpy as np
    a = np.ascontiguousarray(value)
    h = hashlib.sha256(json.dumps([str(a.dtype), list(a.shape)]).encode())
    h.update(memoryview(a).cast("B"))
    return h.hexdigest()


# ----------------------------------------------------------------------------- pinned kernels (unmodified function ASTs)
def _load(relative, names, namespace):
    path = REV / relative
    need(sha(path) == PINS[relative], "Pinned kernel source changed: " + relative)
    tree = ast.parse(path.read_text(), filename=str(path))
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    need({node.name for node in nodes} == set(names), "Missing pinned function in " + relative)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    return SimpleNamespace(**{name: namespace[name] for name in names})


@lru_cache(None)
def core():
    return _load("external_annotation_v2/core.py", ("select_panel", "count_features", "score"), {"need": need, "Counter": Counter})


@lru_cache(None)
def summary():
    return _load("external_annotation_v2/summarize.py", ("matched", "interval"), {"need": need, "Counter": Counter})


@lru_cache(None)
def independent():
    return _load("external_annotation_v2/replay.py", ("manual_predict",), {"need": need, "Counter": Counter})


@lru_cache(None)
def skin_statistics():
    import numpy as np
    import pandas as pd
    inherited = SimpleNamespace(core=core, summary=summary)
    namespace = dict(np=np, pd=pd, inherited=inherited, c=SimpleNamespace(need=need))
    return _load("skin_annotation_production_v2/pipeline.py", ("subtract", "endpoint"), namespace)


@lru_cache(None)
def environment():
    relative = "external_scale_v2/evaluation_freeze/PROBE_ENVIRONMENT.json"
    need(sha(REV / relative) == PINS[relative], "Probe environment record changed")
    return json.loads((REV / relative).read_text())


def validate_environment():
    import importlib.metadata
    expected = environment()["versions"]
    actual = {p: importlib.metadata.version(p) for p in expected}
    need(actual == expected, "Probe package versions differ from the stored probe environment: " + json.dumps(actual))
    return actual


# ----------------------------------------------------------------------------- units
def arm_name(mask, variant):
    return "none" if mask == "none" else f"{mask}-{variant}"


def units():
    """A unit = cohort x mask x library-size variant x configuration x donor fold; all label levels.

    role 'gate'  : all-ones mask (every stored count kept). 't1' = one thread (reference of every contrast and gate
                   against E2's single-thread fits); 'anchor' = configuration P at the thread count of the stored
                   production fits (gate against E2's anchor fits = the published numbers).
    role 'main'  : counts masked to the model's per-cell input, one thread.
    """
    out = {}
    for cohort, cfg in COHORTS.items():
        for config in CONFIGS:
            for fold in range(4):
                uid = f"{cohort}.none.{config}.fold{fold}.t1"
                out[uid] = dict(id=uid, cohort=cohort, mask="none", variant="none", config=config, fold=fold, role="gate", threads=1,
                                dir=f"{cohort}/none/{config}/fold{fold}")
        for fold in range(4):
            uid = f"{cohort}.none.P.fold{fold}.anchor"
            out[uid] = dict(id=uid, cohort=cohort, mask="none", variant="none", config="P", fold=fold, role="gate",
                            threads=cfg["stored_threads"], dir=f"{cohort}/none/P_anchor/fold{fold}")
        for model in MODELS:
            for variant in VARIANTS:
                for config in CONFIGS:
                    for fold in range(4):
                        uid = f"{cohort}.{model}.{variant}.{config}.fold{fold}"
                        out[uid] = dict(id=uid, cohort=cohort, mask=model, variant=variant, config=config, fold=fold, role="main",
                                        threads=1, dir=f"{cohort}/{model}-{variant}/{config}/fold{fold}")
    return out


def unit_marker(unit):
    return FITS / unit["dir"] / "UNIT_COMPLETE.json"


def fit_dir(unit, level):
    return FITS / unit["dir"] / level


def mask_path(cohort, model):
    return MASKS / f"mask_{model}_{cohort}.npz"


def mask_receipt(cohort, model):
    return MASKS / f"mask_{model}_{cohort}.COMPLETE.json"


def mask_recheck(cohort, model):
    return MASKS / f"mask_{model}_{cohort}.RECHECK.json"


def mask_gate(cohort, model):
    """Effective outcome of the mask gate: the first evaluation, or - where the first evaluation failed - the second
    evaluation of the same mask file (AMENDMENTS.md, deviation 1). None while no receipt exists."""
    if not mask_receipt(cohort, model).exists():
        return None
    first = read(mask_receipt(cohort, model))
    if first["status"] == "PASS":
        return dict(status="PASS", mask_sha256=first["mask_sha256"], basis="first evaluation")
    if mask_recheck(cohort, model).exists():
        second = read(mask_recheck(cohort, model))
        need(second["mask_sha256"] == first["mask_sha256"], "Second evaluation refers to another mask file")
        return dict(status=second["status"], mask_sha256=first["mask_sha256"], basis="second evaluation (AMENDMENTS deviation 1)")
    return dict(status="FAIL", mask_sha256=first["mask_sha256"], basis="first evaluation")


def invocation(cohort, model):
    job = REV / COHORTS[cohort]["encoder_jobs"].format(model=model)
    need((job / "VERIFIED.json").exists(), "Encoder job not verified: " + str(job))
    return job / "invocations" / Path(read(job / "COMPLETE.json")["invocation"]).name


def load_inputs(cohort):
    """Counts and assignments exactly as the stored production of that cohort read them (as in E2)."""
    import anndata as ad
    import numpy as np
    import pandas as pd
    cfg = COHORTS[cohort]
    need(sha(REV / cfg["assignments"]) == cfg["assignments_sha256"] and sha(REV / cfg["counts"]) == cfg["counts_sha256"], "Frozen inputs changed")
    a = pd.read_csv(REV / cfg["assignments"], keep_default_na=False)
    need(len(a) == cfg["cells"] and a.cell_id.is_unique and a.donor_id.nunique() == cfg["donors"], "Assignments differ from the frozen cohort")
    need(set(a.donor_fold) == set(range(4)) and a.groupby("donor_id").donor_fold.nunique().eq(1).all(), "Invalid donor folds")
    data = ad.read_h5ad(REV / cfg["counts"])
    need(data.obs_names.tolist() == a.cell_id.tolist() and data.n_vars == cfg["genes"], "Counts and assignments differ in order/shape")
    x = data.X.tocsr()
    if cfg["cast_float64_at_load"]:
        x = x.astype(np.float64)
    need(np.isfinite(x.data).all() and (x.data >= 0).all() and (x.data == np.floor(x.data)).all(), "Not raw counts")
    return a, x, data.var


def apply_mask(x, mask):
    """Counts with every entry outside the mask set to zero; dtype and row order of x are kept."""
    import numpy as np
    need(mask.shape == x.shape and mask.dtype == np.bool_, "Mask shape/dtype")
    xm = x.multiply(mask).tocsr()
    xm.eliminate_zeros()
    xm.sort_indices()
    need(xm.dtype == x.dtype, "Masked counts changed dtype")
    return xm


def all_ones_mask(x):
    """Mask that keeps every stored count (the gate arm goes through the same masking code)."""
    import numpy as np
    m = (x != 0).tocsr()
    need(m.dtype == np.bool_, "Pattern dtype")
    return m

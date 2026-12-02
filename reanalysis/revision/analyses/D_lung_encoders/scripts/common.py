"""Shared paths and small I/O helpers for workstream D (lung encoders). No science here."""
import hashlib
import json
import os
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent          # .../revision/D_lung_encoders/scripts
D = HERE.parent                                 # .../revision/D_lung_encoders
REV = D.parents[1]                              # .../work/as_revision_20261102
PROJECT = REV.parents[1]                        # .../cellcleanroom_repair_20260928
SOURCE_H5AD = (REV / "revision/B_reference_screen/data/h5ad/"
               "lung_hlca_core__066943a2-fdac-4b29-b348-40cede398e4e/"
               "688185ad-11c2-4172-a53a-f4f1f4076860.h5ad")
SOURCE_SHA256 = "1cbdde1e513a31bdb6a3f70296e2d0612760d2af4032e239c94596ea87b44007"
STUDY = "Banovich_Kropski_2020"
NULL_LABELS = {"", "nan", "None", "Unknown", "unknown"}
MODELS = ("geneformer_v1", "scgpt_cp", "uce_4l", "uce_33l")
DIMS = {"geneformer_v1": 256, "scgpt_cp": 512, "uce_4l": 1280, "uce_33l": 1280}
ENVS = {"geneformer_v1": "venv-geneformer", "scgpt_cp": "venv-scgpt-repair-v2",
        "uce_4l": "venv-uce-repair-v2", "uce_33l": "venv-uce-repair-v2"}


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
    if not path.is_relative_to(D) or path == D:
        raise ValueError("Write outside workstream D refused: " + str(path))
    return path


def write_new(path, value):
    """Write-once JSON (never overwrites an existing record)."""
    path = owned(path)
    with path.open("x") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())


def write_status(path, value):
    """Atomically replace a live status file (status only; receipts use write_new)."""
    path = owned(path)
    tmp = path.with_name(path.name + ".tmp-" + uuid.uuid4().hex)
    with tmp.open("x") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def ordered_digest(values):
    """Same length-prefixed digest as cellcleanroom.repair_contract_v1.ordered_digest."""
    h = hashlib.sha256()
    for value in values:
        data = str(value).encode("utf-8")
        h.update(len(data).to_bytes(8, "big"))
        h.update(data)
    return h.hexdigest()


def is_adult(stage):
    """Workstream B rule (03b_prepare_lung_hlca_core.py)."""
    import re
    s = str(stage)
    m = re.match(r"(\d+)-year-old", s)
    if m:
        return int(m.group(1)) >= 18
    return "decade" in s and not any(k in s for k in ("first decade", "second decade"))


def eligible_mask(obs):
    """Protocol section 3; metadata only."""
    import numpy as np
    s = lambda c: obs[c].astype(str)
    finest = obs["ann_finest_level"]
    return (s("study").eq(STUDY) & obs["development_stage"].map(is_adult).astype(bool)
            & s("disease").eq("normal") & s("suspension_type").eq("cell")
            & s("assay").str.startswith("10x") & s("tissue").eq("lung parenchyma")
            & finest.notna() & ~finest.astype(str).isin(NULL_LABELS)).to_numpy(dtype=bool)

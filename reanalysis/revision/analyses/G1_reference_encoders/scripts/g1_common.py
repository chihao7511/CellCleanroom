"""Workstream G1 (reference panels x frozen encoders): paths, constants, small I/O helpers. No science here.
Everything outside revision/G1_reference_encoders is read-only."""
import hashlib
import json
import os
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent            # .../revision/G1_reference_encoders/scripts
G1 = HERE.parent
R = G1.parent                                     # .../revision
REV = R.parent                                    # .../work/as_revision_20261102
B2 = R / "B2_lung_reference_transfer"
D = R / "D_lung_encoders"
SCREEN = R / "B_reference_screen"
FULL_H5AD = SCREEN / "data/h5ad/lung_hlca_full__9f222629-9e39-47d0-b83f-e08d610c7479/5f863718-02a6-46cb-83e7-52be988b915b.h5ad"
FULL_SHA256 = "ab7348fb57e9cf15077c60d9a62b990b92edf9a7028fead2675b3bb21c864308"
PY_PROBE = "python"
PY_B2 = str(R / "envs/B/bin/python")

QUERY_STUDY = "Banovich_Kropski_2020"
REFERENCES = ("Misharin_Budinger_2018", "Lafyatis_Rojas_2019", "Teichmann_Meyer_2019", "Meyer_2021", "Schiller_2021")
LABEL_ORIGIN = {"Misharin_Budinger_2018": "manual", "Lafyatis_Rojas_2019": "manual", "Teichmann_Meyer_2019": "manual",
                "Meyer_2021": "transferred", "Schiller_2021": "transferred"}
COMPOSITIONS = ("native", "matched")
L8 = ("AT2", "Dendritic cells", "EC venous", "Fibroblasts", "Macrophages", "Monocytes", "Secretory", "T cell lineage")
MODELS = ("geneformer_v1", "scgpt_cp", "uce_4l", "uce_33l")
DIMS = {"geneformer_v1": 256, "scgpt_cp": 512, "uce_4l": 1280, "uce_33l": 1280}
ENCODER_ARMS = {"geneformer": "geneformer_v1", "scgpt": "scgpt_cp", "uce4": "uce_4l", "uce33": "uce_33l"}
EXPRESSION_ARMS = ("expr_P", "expr_S")
SIX = EXPRESSION_ARMS + tuple(ENCODER_ARMS)        # the six representations of the primary analysis
B2_ARM = "expr_B2recipe"                           # consistency check only
SENS_ARMS = ("expr_P_fullobjquery", "expr_S_fullobjquery")   # secondary S1 (same fits, other query counts)
N_DRAWS, BOOT_SEED = 5000, 20261129
PROBE_THREADS = 1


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


def need(value, message):
    if not value:
        raise ValueError(message)


def owned(path):
    path = Path(path).resolve()
    need(path.is_relative_to(G1) and path != G1, "Write outside workstream G1 refused: " + str(path))
    return path


def write_new(path, value):
    """Write-once JSON."""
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
    """Same length-prefixed digest as cellcleanroom.repair_contract_v1.ordered_digest."""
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


def protocol_sha():
    record = read(G1 / "PROTOCOL.sha256.json")
    need(sha(G1 / "PROTOCOL.md") == record["sha256"], "PROTOCOL.md changed after hashing")
    return record["sha256"]

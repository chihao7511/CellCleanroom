"""G1 equivalence gate: this workstream's copy of the encoder wrapper on the first 64 cells of the workstream-D lung
cohort versus rows 0-63 of D's stored lung embeddings. Criterion = D's: bitwise equality, or maximum absolute
difference <= 1e-6 together with minimum per-cell cosine >= 0.999999. Imports no encoder."""
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import g1_common as g

N = 64
MAX_ABS, MIN_COS = 1e-6, 0.999999
OUT = g.owned(g.G1 / "results/equivalence_gate")
FILES = {"embedding.npy": "final L2", "raw_embedding.npy": "final raw"}
GF = {"secondary_layer_minus2_l2.npy": "penultimate L2", "secondary_layer_minus2_raw.npy": "penultimate raw"}


def main(attempt):
    target = OUT / attempt
    target.mkdir(parents=True, exist_ok=False)
    rows, summary = [], {}
    for model in g.MODELS:
        job = g.G1 / "runs" / ("gate_" + model)
        if not (job / "COMPLETE.json").exists() or not (job / "VERIFIED.json").exists():
            summary[model] = dict(status="NOT_RUN_OR_NOT_VERIFIED")
            continue
        marker = g.read(job / "COMPLETE.json")
        mine = Path(marker["invocation"])
        assert g.sha(mine / "COMPLETE.json") == marker["completion_sha256"]
        assert g.read(job / "VERIFIED.json")["status"] == "PASS_INDEPENDENT_OUTPUT_AND_BATCH_INTEGRITY"
        d_job = g.D / "runs" / ("lung_" + model)
        d_marker = g.read(d_job / "COMPLETE.json")
        stored = d_job / "invocations" / Path(d_marker["invocation"]).name
        assert g.sha(stored / "COMPLETE.json") == d_marker["completion_sha256"]
        assert g.read(d_job / "VERIFIED.json")["completion_sha256"] == d_marker["completion_sha256"]
        d_done = g.read(stored / "COMPLETE.json")
        ids = g.read(mine / "embedding_cell_ids.json")
        assert len(ids) == N and ids == g.read(stored / "embedding_cell_ids.json")[:N], "Gate cells are not the lung prefix"
        ok = True
        for name, label in {**FILES, **(GF if model == "geneformer_v1" else {})}.items():
            assert g.sha(stored / name) == d_done["output_sha256"][name], "Stored D embedding changed: " + name
            a = np.load(mine / name, allow_pickle=False)
            b = np.array(np.load(stored / name, allow_pickle=False, mmap_mode="r")[:N])
            assert a.shape == b.shape
            bitwise = bool(a.dtype == b.dtype and a.tobytes() == b.tobytes())
            a64, b64 = a.astype(np.float64), b.astype(np.float64)
            diff = np.abs(a64 - b64)
            cos = (a64 * b64).sum(1) / (np.linalg.norm(a64, axis=1) * np.linalg.norm(b64, axis=1))
            passed = bool(bitwise or (diff.max() <= MAX_ABS and cos.min() >= MIN_COS))
            ok &= passed
            rows.append(dict(model=model, file=name, representation=label, cells=N, dimension=a.shape[1], dtype=str(a.dtype),
                bitwise_equal=bitwise, max_abs_diff=float(diff.max()), mean_abs_diff=float(diff.mean()),
                min_cosine=float(cos.min()), mean_cosine=float(cos.mean()), cells_bitwise_equal=int((a == b).all(axis=1).sum()),
                passed=passed, gate_sha256=g.sha(mine / name)))
        ms, ds = g.read(mine / "STARTED.json"), g.read(stored / "STARTED.json")
        mb, db = ms["binding"], ds["binding"]
        me, de = ms["preflight"]["environment"], ds["preflight"]["environment"]
        summary[model] = dict(status="PASS" if ok else "FAIL", gate_invocation=str(mine), d_invocation=str(stored),
            same_assets_digest=mb["assets_digest"] == db["assets_digest"], same_kernel_code_digest=mb["code_digest"] == db["code_digest"],
            same_environment_digest=mb["environment_digest"] == db["environment_digest"],
            same_wrapper_code_digest=mb["v2_code_digest"] == db["v2_code_digest"],
            environment_fields_that_differ={k: dict(gate=me.get(k), d=de.get(k)) for k in sorted(set(me) | set(de))
                                            if me.get(k) != de.get(k) and k != "pip_freeze"},
            gate_wall_seconds=g.read(mine / "COMPLETE.json")["wall_seconds"])
    with (target / "equivalence_gate.tsv").open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["model"], delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    result = dict(utc=g.now(), cells=N, reference="rows 0-63 of D_lung_encoders/runs/lung_<model> (same cells, same order)",
        criterion=dict(bitwise_equal_or=dict(max_abs_diff=MAX_ABS, min_cosine=MIN_COS)), models=summary,
        passed_models=[m for m in g.MODELS if summary.get(m, {}).get("status") == "PASS"],
        table_sha256=g.sha(target / "equivalence_gate.tsv"), code_sha256=g.sha(__file__), protocol_sha256=g.protocol_sha(),
        reference_forward_passes_before_gate=0)
    g.write_new(target / "GATE.json", result)
    print(json.dumps(result, indent=1))
    for r in rows:
        print(r["model"], r["file"], "bitwise", r["bitwise_equal"], "max_abs", r["max_abs_diff"], "min_cos", r["min_cosine"], "PASS" if r["passed"] else "FAIL")


if __name__ == "__main__":
    main(sys.argv[1])

"""Equivalence gate: wrapper output on the first 64 skin cells versus the stored skin production
embeddings for the same cells. Imports no encoder. Writes results/equivalence_gate/."""
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c

N = 64
MAX_ABS, MIN_COS = 1e-6, 0.999999
SKIN = c.REV / "skin_inference_v1/jobs"
OUT = c.owned(c.D / "results/equivalence_gate")
FILES = {"embedding.npy": "final L2", "raw_embedding.npy": "final raw"}
GF = {"secondary_layer_minus2_l2.npy": "penultimate L2", "secondary_layer_minus2_raw.npy": "penultimate raw"}


def main(attempt):
    target = OUT / attempt
    target.mkdir(parents=True, exist_ok=False)
    rows, summary = [], {}
    for model in c.MODELS:
        job = c.D / "runs" / ("gate_" + model)
        record = dict(model=model)
        if not (job / "COMPLETE.json").exists() or not (job / "VERIFIED.json").exists():
            summary[model] = dict(status="NOT_RUN_OR_NOT_VERIFIED")
            continue
        marker = c.read(job / "COMPLETE.json")
        mine = Path(marker["invocation"])
        assert c.sha(mine / "COMPLETE.json") == marker["completion_sha256"]
        assert c.read(job / "VERIFIED.json")["status"] == "PASS_INDEPENDENT_OUTPUT_AND_BATCH_INTEGRITY"
        skin_job = SKIN / ("skin34k_v1_" + model)
        skin_marker = c.read(skin_job / "COMPLETE.json")
        skin = skin_job / "invocations" / Path(skin_marker["invocation"]).name
        assert c.sha(skin / "COMPLETE.json") == skin_marker["completion_sha256"]
        skin_done = c.read(skin / "COMPLETE.json")
        ids = c.read(mine / "embedding_cell_ids.json")
        assert len(ids) == N and ids == c.read(skin / "embedding_cell_ids.json")[:N], "Gate cells are not the skin prefix"
        ok = True
        for name, label in {**FILES, **(GF if model == "geneformer_v1" else {})}.items():
            assert c.sha(skin / name) == skin_done["output_sha256"][name], "Stored skin embedding changed: " + name
            a = np.load(mine / name, allow_pickle=False)
            b = np.array(np.load(skin / name, allow_pickle=False, mmap_mode="r")[:N])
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
                passed=passed, gate_sha256=c.sha(mine / name)))
        mine_start, skin_start = c.read(mine / "STARTED.json"), c.read(skin / "STARTED.json")
        mb, sb = mine_start["binding"], skin_start["binding"]
        me, se = mine_start["preflight"]["environment"], skin_start["preflight"]["environment"]
        summary[model] = dict(status="PASS" if ok else "FAIL", gate_invocation=str(mine), skin_invocation=str(skin),
            same_assets_digest=mb["assets_digest"] == sb["assets_digest"],
            same_kernel_code_digest=mb["code_digest"] == sb["code_digest"],
            same_environment_digest=mb["environment_digest"] == sb["environment_digest"],
            environment_fields_equal={k: me.get(k) == se.get(k) for k in sorted(set(me) | set(se))},
            environment_fields_that_differ={k: dict(gate=me.get(k), skin=se.get(k)) for k in sorted(set(me) | set(se))
                                            if me.get(k) != se.get(k) and k != "pip_freeze"},
            gate_wall_seconds=c.read(mine / "COMPLETE.json")["wall_seconds"])
    with (target / "equivalence_gate.tsv").open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["model"], delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    result = dict(utc=c.now(), cells=N, criterion=dict(bitwise_equal_or=dict(max_abs_diff=MAX_ABS, min_cosine=MIN_COS)),
        models=summary, passed_models=[m for m in c.MODELS if summary.get(m, {}).get("status") == "PASS"],
        table_sha256=c.sha(target / "equivalence_gate.tsv"), code_sha256=c.sha(__file__),
        protocol_sha256=c.read(c.D / "PROTOCOL.sha256.json")["sha256"], lung_forward_passes_before_gate=0)
    c.write_new(target / "GATE.json", result)
    print(json.dumps(result, indent=1))
    for r in rows:
        print(r["model"], r["file"], "bitwise", r["bitwise_equal"], "max_abs", r["max_abs_diff"], "min_cos", r["min_cosine"], "PASS" if r["passed"] else "FAIL")


if __name__ == "__main__":
    main(sys.argv[1])

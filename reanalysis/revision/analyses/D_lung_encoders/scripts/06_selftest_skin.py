"""Self-test of the workstream-D probe and scoring code against the stored skin production.

  scoring   replay score.py on the stored skin predictions (seed 20261112) and compare every value of
            the 168 stored skin summary rows.
  fits      refit two skin fold tasks (expression donor0, geneformer donor0; both label levels) with
            run_probes.py and compare panel, predictions, decisions and coefficients with the stored fits.
Reads skin files only; writes under results/selftest_skin. No lung data are touched.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c

SKIN_RUN = c.REV / "skin_annotation_production_v2/runs/skin34k_01"
BRIDGE = c.REV / "skin_encoder_bridge_v1/attempt01"
OUT = c.owned(c.D / "results/selftest_skin")
LEVELS = ["Cell_type", "Cell_type_granular_v2"]
METHODS = ["expression", "geneformer", "scgpt", "uce4", "uce33", "geneformer_secondary"]


def config(fits):
    return dict(name="skin34k_selftest", counts_h5ad=str(BRIDGE / "master_counts.h5ad"),
        counts_sha256="6b9d439bbb42effe2f66c1a6eef7a7d493589802834e2c6bf14166da390d746d",
        assignments=str(BRIDGE / "master_assignments.csv"),
        assignments_sha256="a926394890b94912bcb17539b1ac6a2a9890949721d3730bcfae8b272bb6684a",
        levels=LEVELS, methods=METHODS, bootstrap_seed=20261112, fits=str(fits), out=str(fits),
        embedding_jobs={m: str(c.REV / "skin_inference_v1/jobs" / ("skin34k_v1_" + m)) for m in c.MODELS},
        strata={"atopic eczema": dict(column="disease", value="atopic eczema"), "normal": dict(column="disease", value="normal")})


def scoring():
    OUT.mkdir(exist_ok=True)
    cfg_path = OUT / "scoring_config.json"
    c.write_new(cfg_path, config(SKIN_RUN / "fits"))
    target = OUT / "scoring_replay"
    subprocess.run([sys.executable, "-B", str(c.HERE / "score.py"), str(cfg_path), str(target)], check=True)
    mine = c.read(target / "summary.json")
    stored_path = next((SKIN_RUN / "sessions").glob("*/summary/summary.json"))
    stored = c.read(stored_path)
    key = lambda r: (r["kind"], r["method"], r["level"], r["split"], r["stratum"])
    a, b = {key(r): r for r in mine}, {key(r): r for r in stored}
    assert set(a) == set(b) and len(a) == len(mine) == len(stored) == 168
    worst, compared = 0.0, 0
    for name in a:
        assert a[name]["role"] == b[name]["role"]
        for scope in ("all", "closed"):
            x, y = a[name]["values"][scope], b[name]["values"][scope]
            assert set(x) == set(y)
            for field in x:
                compared += 1
                if isinstance(y[field], float):
                    worst = max(worst, abs(x[field] - y[field]))
                    assert abs(x[field] - y[field]) <= 1e-12, (name, scope, field, x[field], y[field])
                else:
                    assert x[field] == y[field], (name, scope, field, x[field], y[field])
    weights = np.load(target / "donor_weights.npz")
    stored_weights = np.load(stored_path.parent / "weights.npz")
    assert np.array_equal(weights["weights"], stored_weights["weights"]) and weights["donors"].tolist() == stored_weights["donors"].tolist()
    c.write_new(OUT / "SCORING_SELFTEST.json", dict(utc=c.now(), status="PASS_EXACT_REPLAY_OF_STORED_SKIN_SUMMARY", rows=168,
        values_compared=compared, max_abs_difference=worst, tolerance=1e-12, donor_weights_identical=True,
        stored_summary=str(stored_path), stored_summary_sha256=c.sha(stored_path),
        code_sha256={n: c.sha(c.HERE / n) for n in ("score.py", "probe_kernels.py", "06_selftest_skin.py")}))
    print((OUT / "SCORING_SELFTEST.json").read_text())


def fits():
    OUT.mkdir(exist_ok=True)
    cfg_path = OUT / "fit_config.json"
    c.write_new(cfg_path, config(OUT / "fit_replay"))
    tasks = [("expression", "donor", 0), ("geneformer", "donor", 0)]
    procs = []
    for method, split, fold in tasks:      # two workers x two threads
        log = (OUT / f"fit_{method}_{split}{fold}.log").open("x")
        procs.append((subprocess.Popen([sys.executable, "-B", str(c.HERE / "run_probes.py"), "--config", str(cfg_path),
                                        "--method", method, "--split", split, "--fold", str(fold)], stdout=log, stderr=subprocess.STDOUT), log))
    for p, log in procs:
        assert p.wait() == 0, "Self-test fit worker failed"
        log.close()
    rows = []
    for method, split, fold in tasks:
        for level in LEVELS:
            mine = OUT / "fit_replay" / method / f"{split}{fold}" / level
            ref = SKIN_RUN / "fits" / method / f"{split}{fold}" / level
            p, q = pd.read_csv(mine / "predictions.csv", keep_default_na=False), pd.read_csv(ref / "predictions.csv", keep_default_na=False)
            assert p.cell_id.tolist() == q.cell_id.tolist() and p.true_label.tolist() == q.true_label.tolist()
            a, b = np.load(mine / "parameters.npz"), np.load(ref / "parameters.npz")
            d1, d2 = np.load(mine / "decisions.npy"), np.load(ref / "decisions.npy")
            m1, m2 = c.read(mine / "COMPLETE.json"), c.read(ref / "COMPLETE.json")
            s1, s2 = c.read(mine / "STARTED.json"), c.read(ref / "STARTED.json")
            rows.append(dict(method=method, split=split, fold=fold, level=level, query_cells=len(p),
                predictions_identical=bool((p.prediction == q.prediction).all()),
                prediction_mismatches=int((p.prediction != q.prediction).sum()),
                eligible_identical=bool((p.eligible == q.eligible).all()),
                panel_identical=bool(np.array_equal(a["panel"], b["panel"])), classes_identical=bool(np.array_equal(a["classes"], b["classes"])),
                scaled_training_features_sha256_identical=s1["training_features_sha256"] == s2["training_features_sha256"],
                scaled_query_features_sha256_identical=s1["query_features_sha256"] == s2["query_features_sha256"],
                training_labels_sha256_identical=s1["training_labels_sha256"] == s2["training_labels_sha256"],
                coef_bitwise_identical=bool(a["coef"].tobytes() == b["coef"].tobytes()),
                max_abs_coef_diff=float(np.abs(a["coef"] - b["coef"]).max()), max_abs_decision_diff=float(np.abs(d1 - d2).max()),
                iterations=(m1["iterations"], m2["iterations"]), converged=(m1["converged"], m2["converged"])))
    ok = all(r["predictions_identical"] and r["panel_identical"] and r["scaled_training_features_sha256_identical"]
             and r["scaled_query_features_sha256_identical"] and r["training_labels_sha256_identical"] for r in rows)
    c.write_new(OUT / "FIT_SELFTEST.json", dict(utc=c.now(), status="PASS_SKIN_FITS_REPRODUCED" if ok else "FAIL", fits=rows,
        code_sha256={n: c.sha(c.HERE / n) for n in ("run_probes.py", "probe_kernels.py", "06_selftest_skin.py")}))
    print((OUT / "FIT_SELFTEST.json").read_text())
    assert ok


if __name__ == "__main__":
    {"scoring": scoring, "fits": fits}[sys.argv[1]]()

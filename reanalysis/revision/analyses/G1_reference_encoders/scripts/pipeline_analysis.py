"""Detached, resumable driver of the G1 analysis (system python; no science here).

Order: B2 reproduction gate -> determinism gate (expression) -> expression fits -> wait for the four verified reference
embeddings -> determinism gate (encoder) -> encoder fits -> fit inventory -> scoring -> independent replay -> summary
tables. README.md and RECEIPT.json (07_finalize.py) are written afterwards by the operator.
Nothing is scored before every fit exists. Finished steps and units are skipped on restart. Workers: one thread, one
pinned core each, at most 8 at a time (cores given by G1_ANALYSIS_CPUS, default 104-111)."""
import fcntl
import itertools
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import g1_common as g

CPUS = [int(v) for v in os.environ.get("G1_ANALYSIS_CPUS", "104,105,106,107,108,109,110,111").split(",")]
GATE_UNIT = ("native", "Misharin_Budinger_2018")
GATE_ENCODER = "geneformer"
ENV = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
STATE = g.G1 / "status"


def stamp():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")


def note(step, **extra):
    STATE.mkdir(exist_ok=True)
    g.write_status(STATE / "analysis.json", dict(updated_utc=g.now(), driver_pid=os.getpid(), step=step, cpus=CPUS, **extra))
    subprocess.run([sys.executable, "-B", str(g.HERE / "status.py")], check=False)


def run(cmd, log, cpus):
    with open(log, "x") as f:
        return subprocess.run(["taskset", "-c", ",".join(map(str, cpus))] + cmd, stdout=f, stderr=subprocess.STDOUT, cwd=str(g.G1), env=ENV).returncode


def fit_pool(units, root, label):
    """units: list of (arm, composition, reference). Skips finished units; returns the number of failed workers."""
    (g.G1 / "logs/fits").mkdir(parents=True, exist_ok=True)
    todo = [u for u in units if not (g.G1 / root / u[0] / f"{u[1]}__{u[2]}.json").exists()]
    free, running, failed = list(CPUS), [], 0
    while todo or running:
        while todo and free:
            arm, comp, ref = todo.pop(0)
            cpu = free.pop(0)
            log = open(g.G1 / "logs/fits" / f"{label}__{arm}__{comp}__{ref}__{stamp()}.log", "x")
            proc = subprocess.Popen([g.PY_PROBE, "-B", str(g.HERE / "g1_fit.py"), "unit", arm, comp, ref, str(cpu), root], stdout=log, stderr=subprocess.STDOUT, cwd=str(g.G1), env=ENV)
            running.append((proc, cpu, log, (arm, comp, ref)))
        time.sleep(1)
        for item in list(running):
            proc, cpu, log, unit = item
            if proc.poll() is not None:
                log.close()
                running.remove(item)
                free.append(cpu)
                failed += proc.returncode != 0
                note("fits:" + label, last_finished="|".join(unit), returncode=proc.returncode, remaining=len(todo) + len(running), failed=failed)
    return failed


def determinism(part, arms):
    """Each unit is fitted twice in separate processes; every stored array must be byte-identical."""
    path = g.G1 / "results/gate_determinism" / f"GATE_{part}.json"
    if path.exists():
        return g.read(path)["status"] == "PASS"
    import hashlib
    import zipfile
    units = [(arm,) + GATE_UNIT for arm in arms]
    for rep in ("run1", "run2"):
        if fit_pool(units, f"results/gate_determinism/{rep}", f"determinism_{rep}"):
            g.write_new(path, dict(status="FAIL_WORKER", part=part, utc=g.now()))
            return False
    rows, ok = [], True
    for arm, comp, ref in units:
        files = [g.G1 / f"results/gate_determinism/{rep}" / arm / f"{comp}__{ref}.npz" for rep in ("run1", "run2")]
        members = []
        for f in files:
            with zipfile.ZipFile(f) as z:
                members.append({n: hashlib.sha256(z.read(n)).hexdigest() for n in sorted(z.namelist())})
        markers = [g.read(f.with_suffix(".json")) for f in files]
        same = members[0] == members[1]
        keys = ("pred_sha256", "coef_sha256", "intercept_sha256", "training_features_sha256", "query_features_sha256", "iterations")
        same_marker = all(markers[0][k] == markers[1][k] for k in keys)
        ok &= same and same_marker
        rows.append(dict(arm=arm, composition=comp, reference=ref, arrays_compared=sorted(members[0]), all_arrays_byte_identical=same,
                         predictions_identical=markers[0]["pred_sha256"] == markers[1]["pred_sha256"], coefficients_identical=markers[0]["coef_sha256"] == markers[1]["coef_sha256"],
                         features_identical=markers[0]["training_features_sha256"] == markers[1]["training_features_sha256"], iterations=[m["iterations"] for m in markers],
                         threads=[m["threads"] for m in markers], cpus=[m["cpus"] for m in markers], threadpools=markers[0]["threadpools"], pids=[m["pid"] for m in markers]))
    g.write_new(path, dict(status="PASS" if ok else "FAIL", part=part, utc=g.now(), units=rows, threads_per_fit=g.PROBE_THREADS,
                           protocol_sha256=g.protocol_sha(), code_sha256=g.sha(g.HERE / "g1_fit.py")))
    return ok


def main():
    g.protocol_sha()
    g.need(g.read(g.G1 / "data/MATERIALIZED.json")["status"] == "PASS_MATERIALIZED", "Inputs")
    (g.G1 / "logs").mkdir(exist_ok=True)
    with (g.G1 / "status").joinpath("ANALYSIS_DRIVER.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # 1. B2 reproduction gate (also yields the consistency arm)
        gate = g.G1 / "results/gate_b2/GATE.json"
        if not gate.exists():
            note("gate_b2")
            g.need(not (g.G1 / "results/gate_b2").exists(), "Incomplete B2 gate attempt exists; inspect it, move nothing, and report")
            rc = run([g.PY_B2, "-I", "-B", str(g.HERE / "03_gate_b2.py")], g.G1 / "logs" / f"03_gate_b2_{stamp()}.log", CPUS)
            g.need(gate.exists(), f"B2 gate ended without a result (exit {rc})")
        if not g.read(gate)["status"].startswith("PASS"):
            note("STOPPED_B2_GATE_FAILED")
            sys.exit(3)
        # 2. determinism (expression) and expression fits
        note("gate_determinism_expression")
        if not determinism("expression", list(g.EXPRESSION_ARMS)):
            note("STOPPED_DETERMINISM_GATE_FAILED", part="expression")
            sys.exit(3)
        expression_units = [(a, c, r) for a in g.EXPRESSION_ARMS for c in g.COMPOSITIONS for r in g.REFERENCES]
        if fit_pool(expression_units, "results/fits", "main"):
            note("STOPPED_FIT_WORKER_FAILED", part="expression")
            sys.exit(3)
        # 3. reference embeddings
        while not all((g.G1 / "runs" / f"ref_{m}" / "VERIFIED.json").exists() for m in g.MODELS):
            note("waiting_for_reference_embeddings", verified={m: (g.G1 / "runs" / f"ref_{m}" / "VERIFIED.json").exists() for m in g.MODELS})
            time.sleep(120)
        # 4. determinism (encoder) and encoder fits
        note("gate_determinism_encoder")
        if not determinism("encoder", [GATE_ENCODER]):
            note("STOPPED_DETERMINISM_GATE_FAILED", part="encoder")
            sys.exit(3)
        if not (g.G1 / "results/gate_determinism/GATE.json").exists():
            parts = {p: g.read(g.G1 / "results/gate_determinism" / f"GATE_{p}.json") for p in ("expression", "encoder")}
            g.write_new(g.G1 / "results/gate_determinism/GATE.json", dict(status="PASS" if all(v["status"] == "PASS" for v in parts.values()) else "FAIL", utc=g.now(),
                parts={p: dict(status=v["status"], units=[u["arm"] + "|" + u["composition"] + "|" + u["reference"] for u in v["units"]]) for p, v in parts.items()},
                threads_per_fit=g.PROBE_THREADS))
        encoder_units = [(a, c, r) for a in g.ENCODER_ARMS for c in g.COMPOSITIONS for r in g.REFERENCES]
        if fit_pool(encoder_units, "results/fits", "main"):
            note("STOPPED_FIT_WORKER_FAILED", part="encoder")
            sys.exit(3)
        # 5. inventory: every unit present; main-run units of the gate equal the gate runs
        done = g.G1 / "results/fits/COMPLETE.json"
        if not done.exists():
            units = {}
            for arm, comp, ref in itertools.product(g.SIX + (g.B2_ARM,), g.COMPOSITIONS, g.REFERENCES):
                m = g.read(g.G1 / "results/fits" / arm / f"{comp}__{ref}.json")
                g.need(g.sha(g.G1 / "results/fits" / arm / f"{comp}__{ref}.npz") == m["npz_sha256"], "Fit array changed")
                units[f"{arm}|{comp}|{ref}"] = dict(npz_sha256=m["npz_sha256"], converged=m["converged"], iterations=m["iterations"])
            third = {}
            for arm in list(g.EXPRESSION_ARMS) + [GATE_ENCODER]:
                a = g.read(g.G1 / "results/fits" / arm / f"{GATE_UNIT[0]}__{GATE_UNIT[1]}.json")
                b = g.read(g.G1 / "results/gate_determinism/run1" / arm / f"{GATE_UNIT[0]}__{GATE_UNIT[1]}.json")
                third[arm] = all(a[k] == b[k] for k in ("pred_sha256", "coef_sha256", "training_features_sha256"))
            g.write_new(done, dict(utc=g.now(), units=len(units), not_converged=sorted(k for k, v in units.items() if not v["converged"]),
                                   main_run_equals_determinism_gate_run=third, unit_records=units, protocol_sha256=g.protocol_sha()))
        # 6. scoring, replay, receipt
        for name, script, marker in (("score", "05_score.py", "results/tables/COMPLETE.json"), ("replay", "06_replay_check.py", "results/tables/INDEPENDENT_REPLAY.json"),
                                     ("tables", "08_summary_tables.py", "results/SUMMARY_TABLES.md")):
            if not (g.G1 / marker).exists():
                note(name)
                rc = run([g.PY_PROBE, "-B", str(g.HERE / script)], g.G1 / "logs" / f"{script[:-3]}_{stamp()}.log", CPUS[:4])
                if rc != 0:
                    note("STOPPED_" + name.upper() + "_FAILED", returncode=rc)
                    sys.exit(3)
        note("COMPLETE")


if __name__ == "__main__":
    main()

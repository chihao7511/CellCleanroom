"""Detached probe scheduler for the lung cohort (system python; no science here).

Runs the 48 fold tasks (6 representations x 2 splits x 4 folds; two label levels each = 96 fits)
with at most four workers of two threads (<= 8 threads). A representation's tasks become eligible
when its lung embedding job has been independently verified; expression is eligible at once.
Completed fits are never refitted (resume in place). After all tasks: scoring into results/tables.
Requires the two skin self-tests to have passed.
"""
import fcntl
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c

PY = "python"
MODEL_OF = {"geneformer": "geneformer_v1", "geneformer_secondary": "geneformer_v1", "scgpt": "scgpt_cp", "uce4": "uce_4l", "uce33": "uce_33l"}
ORDER = ("expression", "geneformer", "geneformer_secondary", "scgpt", "uce4", "uce33")
REPORT_ORDER = ["expression", "geneformer", "scgpt", "uce4", "uce33", "geneformer_secondary"]
MAX_WORKERS = 4
OUT = c.D / "results/probes"
STATE = c.D / "status"


def refresh(state, **extra):
    STATE.mkdir(exist_ok=True)
    c.write_status(STATE / "probes.json", dict(updated_utc=c.now(), driver_pid=os.getpid(), state=state, **extra))
    subprocess.run([sys.executable, "-B", str(c.HERE / "status.py")], check=False)


def main():
    protocol = c.read(c.D / "PROTOCOL.sha256.json")
    assert c.sha(c.D / "PROTOCOL.md") == protocol["sha256"], "Protocol changed after hashing"
    assert c.read(c.D / "results/selftest_skin/SCORING_SELFTEST.json")["status"] == "PASS_EXACT_REPLAY_OF_STORED_SKIN_SUMMARY"
    assert c.read(c.D / "results/selftest_skin/FIT_SELFTEST.json")["status"] == "PASS_SKIN_FITS_REPRODUCED"
    gates = sorted((c.D / "results/equivalence_gate").glob("*/GATE.json"))
    passed = c.read(gates[-1])["passed_models"]
    methods = [m for m in REPORT_ORDER if m == "expression" or MODEL_OF[m] in passed]
    receipt = c.read(c.D / "data/lung/lung_receipt.json")
    cfg = dict(name="lung_hlca_banovich27k", counts_h5ad=receipt["input_h5ad"], counts_sha256=receipt["input_sha256"],
        assignments=receipt["selection_manifest_path"], assignments_sha256=receipt["selection_manifest_sha256"],
        levels=["coarse_label", "fine_label"],
        level_names={"coarse_label": "coarse (HLCA ann_level_3)", "fine_label": "fine (HLCA ann_finest_level)"},
        methods=methods, bootstrap_seed=20261125, fits=str(OUT / "fits"), out=str(OUT / "fits"),
        embedding_jobs={m: str(c.D / "runs" / ("lung_" + m)) for m in c.MODELS},
        strata={"coarse_native_level3_only": dict(column="coarse_native_level3", value="1", levels=["coarse_label"])},
        protocol_sha256=protocol["sha256"])
    OUT.mkdir(parents=True, exist_ok=True)
    (c.D / "logs/probes").mkdir(parents=True, exist_ok=True)
    cfg_path = OUT / "CONFIG.json"
    if cfg_path.exists():
        assert c.read(cfg_path) == cfg, "Probe configuration drift; refuse to mix"
    else:
        c.write_new(cfg_path, cfg)
    with (OUT / "DRIVER.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        tasks = [(m, s, f) for m in ORDER if m in methods for s in ("random", "donor") for f in range(4)]
        done = lambda t: all((OUT / "fits" / t[0] / f"{t[1]}{t[2]}" / level / "COMPLETE.json").exists() for level in cfg["levels"])
        ready = lambda t: t[0] == "expression" or (c.D / "runs" / ("lung_" + MODEL_OF[t[0]]) / "VERIFIED.json").exists()
        pending = [t for t in tasks if not done(t)]
        active, failed = {}, []
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        while pending or active:
            for t, (proc, stream, log, tick) in list(active.items()):
                rc = proc.poll()
                if rc is None:
                    continue
                stream.close()
                del active[t]
                c.write_new(log.with_suffix(".exit.json"), dict(task=list(t), returncode=rc, finished_utc=c.now(),
                    wall_seconds=time.monotonic() - tick, log_sha256=c.sha(log)))
                if rc != 0 or not done(t):
                    failed.append(list(t))
            if failed and not active:
                refresh("FAILED", failed_tasks=failed, note="fit worker failed; records kept; no automatic retry")
                sys.exit(2)
            if not failed:
                for t in list(pending):
                    if len(active) >= MAX_WORKERS:
                        break
                    if not ready(t):
                        continue
                    pending.remove(t)
                    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
                    log = c.D / "logs/probes" / f"{t[0]}__{t[1]}{t[2]}__{stamp}.log"
                    stream = log.open("x")
                    proc = subprocess.Popen([PY, "-B", str(c.HERE / "run_probes.py"), "--config", str(cfg_path), "--method", t[0],
                                             "--split", t[1], "--fold", str(t[2])], stdout=stream, stderr=subprocess.STDOUT, env=env, cwd=str(c.D))
                    active[t] = (proc, stream, log, time.monotonic())
            waiting = sorted({t[0] for t in pending if not ready(t)})
            refresh("RUNNING" if active else "WAITING_FOR_EMBEDDINGS", tasks_total=len(tasks),
                    tasks_done=sum(done(t) for t in tasks), active=[list(t) for t in active], waiting_for_embeddings=waiting)
            time.sleep(20)
        assert all(done(t) for t in tasks)
        inventory = {}
        for t in tasks:
            for level in cfg["levels"]:
                p = OUT / "fits" / t[0] / f"{t[1]}{t[2]}" / level / "COMPLETE.json"
                inventory[str(p.relative_to(OUT))] = c.sha(p)
        if not (OUT / "COMPLETE.json").exists():
            c.write_new(OUT / "COMPLETE.json", dict(utc=c.now(), status="ALL_FITS_COMPLETE", methods=methods, tasks=len(tasks),
                fits=len(inventory), fit_receipts_sha256=inventory, config_sha256=c.sha(cfg_path)))
        refresh("SCORING", tasks_total=len(tasks), tasks_done=len(tasks))
        if not (c.D / "results/tables/COMPLETE.json").exists():
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
            target = c.D / "results/tables"
            if target.exists():      # an earlier scoring attempt failed part-way: keep it aside, never overwrite
                os.rename(target, c.D / f"results/tables.failed-{stamp}")
            with (c.D / "logs" / f"score_{stamp}.log").open("x") as f:
                rc = subprocess.run([PY, "-B", str(c.HERE / "score.py"), str(cfg_path), str(target)], stdout=f, stderr=subprocess.STDOUT,
                                    env=env, cwd=str(c.D)).returncode
            if rc != 0:
                refresh("SCORING_FAILED", note=f"see logs/score_{stamp}.log")
                sys.exit(3)
        refresh("COMPLETE", tasks_total=len(tasks), tasks_done=len(tasks))


if __name__ == "__main__":
    main()

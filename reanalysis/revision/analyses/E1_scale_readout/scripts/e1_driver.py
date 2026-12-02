"""E1 detached, resumable driver (no science here).

Phases: gate fits (original numerical thread count, one CPU per thread) -> gate comparison per cohort ->
grid (single-threaded workers, one pinned CPU each; only cohorts with gate PASS) -> scoring -> receipt.
At most len(CPUS) = 10 CPUs are in use at any time. Finished units are never refitted. STATUS.json is rewritten
atomically every poll. A failed worker is recorded and not retried automatically; relaunching resumes.
Usage: e1_driver.py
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
import e1_common as c

POLL = 20
COST = {"blood": 10, "skin": 5, "lung": 3}
REP_COST = {"uce4": 5, "uce33": 5, "expression": 4, "scgpt": 2.5, "geneformer": 2}
ENV = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
STARTED = c.now()


def phase_done(task, phase):
    cohort, rep, fold = task
    return all(c.unit_paths(cohort, rep, fold, u["id"])[1].exists() for u in c.units(cohort, rep) if u["phase"] == phase)


def gate_status(cohort):
    path = c.E1 / "results/gate" / cohort / "GATE.json"
    return c.read(path)["status"] if path.exists() else "PENDING"


def counts():
    out = {}
    for cohort in c.COHORT_ORDER:
        total = sum(len(c.units(cohort, rep)) for rep in c.REPS) * len(c.FOLDS)
        done = len(list((c.FITS / cohort).glob("*/fold*/*.json"))) if (c.FITS / cohort).exists() else 0
        out[cohort] = dict(units_total=total, units_done=done, gate=gate_status(cohort))
    return out


def status(state, **extra):
    c.write_status(c.E1 / "STATUS.json", dict(updated_utc=c.now(), driver_started_utc=STARTED, driver_pid=os.getpid(), state=state,
        cpus=list(c.CPUS), loadavg=list(os.getloadavg()), cohorts=counts(), **extra))


def launch(args, cpus, name):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
    log = c.E1 / "logs/tasks" / f"{name}__{stamp}.log"
    stream = log.open("x")
    proc = subprocess.Popen([c.PY, "-B", *args], stdout=stream, stderr=subprocess.STDOUT, env=ENV, cwd=str(c.E1),
                            preexec_fn=lambda: os.sched_setaffinity(0, set(cpus)))
    return dict(proc=proc, stream=stream, log=log, cpus=cpus, tick=time.monotonic(), name=name)


def run_pool(phase, pending, width_of, state):
    """Run tasks on the CPU pool; each task takes width_of(task) CPUs. Returns the list of failed tasks."""
    free, active, failed = list(c.CPUS), {}, []
    total = len(pending)
    pending = list(pending)
    while pending or active:
        for task, job in list(active.items()):
            rc = job["proc"].poll()
            if rc is None:
                continue
            job["stream"].close()
            free.extend(job["cpus"])
            free.sort()
            del active[task]
            c.write_new(job["log"].with_suffix(".exit.json"), dict(task=list(task), phase=phase, returncode=rc, finished_utc=c.now(),
                wall_seconds=time.monotonic() - job["tick"], cpus=job["cpus"]))
            if rc != 0 or not phase_done(task, phase):
                failed.append(list(task))
        for task in list(pending):
            width = width_of(task)
            if len(free) < width:
                break
            cpus, free = free[:width], free[width:]
            pending.remove(task)
            cohort, rep, fold = task
            active[task] = launch([str(c.HERE / "e1_task.py"), cohort, rep, str(fold), phase, ",".join(map(str, cpus)), str(width)],
                                  cpus, f"{phase}__{cohort}__{rep}__fold{fold}")
        status(state, phase=phase, tasks_total=total, tasks_pending=len(pending), tasks_failed=failed,
               active=[dict(task=list(t), cpus=j["cpus"], minutes=round((time.monotonic() - j["tick"]) / 60, 1)) for t, j in active.items()])
        if pending or active:
            time.sleep(POLL)
    return failed


def run_one(args, name, state):
    job = launch(args, [c.CPUS[0]], name)
    while job["proc"].poll() is None:
        status(state, step=name)
        time.sleep(5)
    job["stream"].close()
    return job["proc"].returncode, job["log"]


def main():
    protocol = c.read(c.E1 / "PROTOCOL.sha256.json")
    assert c.sha(c.E1 / "PROTOCOL.md") == protocol["sha256"], "Protocol changed after hashing"
    assert (c.E1 / "results/INPUTS.json").exists(), "Input manifest missing"
    (c.E1 / "logs/tasks").mkdir(parents=True, exist_ok=True)
    c.FITS.mkdir(parents=True, exist_ok=True)
    with (c.E1 / "results/DRIVER.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        failures = {}
        # 1. gate fits (thread count of the stored fits; one CPU per thread)
        pending = [t for t in c.tasks() if not phase_done(t, "gate") and gate_status(t[0]) == "PENDING"]
        failures["gate_fits"] = run_pool("gate", pending, lambda t: c.COHORTS[t[0]]["original_threads"], "GATE_FITS")
        # 2. gate comparison
        for cohort in c.COHORT_ORDER:
            if gate_status(cohort) == "PENDING" and all(phase_done(t, "gate") for t in c.tasks() if t[0] == cohort):
                rc, log = run_one([str(c.HERE / "e1_gate.py"), cohort], f"gatecompare__{cohort}", "GATE_COMPARE")
                if rc != 0:
                    failures.setdefault("gate_compare", []).append(cohort)
        passed = [cohort for cohort in c.COHORT_ORDER if gate_status(cohort) == "PASS"]
        # 3. grid, only for cohorts that passed
        pending = [t for t in c.tasks() if t[0] in passed and not phase_done(t, "grid")]
        pending.sort(key=lambda t: -COST[t[0]] * REP_COST[t[1]])
        failures["grid"] = run_pool("grid", pending, lambda t: 1, "GRID")
        complete = bool(passed) and all(phase_done(t, "grid") for t in c.tasks() if t[0] in passed)
        if not complete or any(failures.values()):
            status("STOPPED_INCOMPLETE", failures=failures, passed_gate=passed,
                   note="see logs/tasks/*.exit.json; relaunching the driver resumes without refitting finished units")
            sys.exit(2)
        # 4. scoring (new directory; an unfinished earlier attempt is kept aside)
        target = c.E1 / "results/tables"
        if not (target / "COMPLETE.json").exists():
            if target.exists():
                os.rename(target, c.E1 / ("results/tables.failed-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")))
            rc, log = run_one([str(c.HERE / "e1_score.py"), str(target)], "score", "SCORING")
            if rc != 0:
                status("SCORING_FAILED", failures=failures, passed_gate=passed, note=str(log))
                sys.exit(3)
        rc, log = run_one([str(c.HERE / "e1_finalize.py")], "finalize", "FINALIZING")
        status("COMPLETE" if rc == 0 else "FINALIZE_FAILED", failures=failures, passed_gate=passed,
               not_passed_gate=[x for x in c.COHORT_ORDER if x not in passed])


if __name__ == "__main__":
    main()
